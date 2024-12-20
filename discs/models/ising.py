"""Ising Energy Function."""

from discs.models import abstractmodel
import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.linalg import eigh
import ml_collections
import numpy as np
from jax.nn import sigmoid

class Ising(abstractmodel.AbstractModel):
  """Ising Distribution with Cyclic 2D Lattice."""

  def __init__(self, config: ml_collections.ConfigDict):
    self.shape = config.shape
    self.lambdaa = config.lambdaa
    self.init_sigma = config.init_sigma
    self.mu = config.mu
    self.steps = 0

    self.dim = int(np.prod(self.shape))

  def make_init_params(self, rnd):
    params = {}
    # connectivity strength
    params_weight_h = -self.lambdaa * jnp.ones(self.shape)
    params_weight_v = -self.lambdaa * jnp.ones(self.shape)

    params_b = (
        2 * jax.random.uniform(rnd, shape=self.shape) - 1
    ) * self.init_sigma
    indices = jnp.indices(self.shape)
    inner_outter = self.mu * jnp.where(
        (indices[0] / self.shape[0] - 0.5) ** 2
        + (indices[1] / self.shape[1] - 0.5) ** 2
        < 0.5 / jnp.pi,
        1,
        -1,
    )
    params_b += inner_outter
    params['params'] = jnp.array([params_weight_h, params_weight_v, params_b])
    self.params = params
    self.make_init_dense_params()
    return params
  
  def make_init_dense_params(self):
      params = self.params['params']
      H = params[0]
      V = params[1]
      params_b = params[2]
      n, _ = H.shape
      num_nodes = n * n
      A = jnp.zeros((num_nodes, num_nodes), dtype=jnp.float32)
      indices = jnp.arange(num_nodes).reshape(n, n)
      diagonal_indices = indices.reshape(-1)
      
      left_indices = jnp.ones((n, n), dtype=bool)
      left_indices = left_indices.at[:, 0].set(False)
      left_indices = left_indices.reshape(-1)
      A = A.at[diagonal_indices[left_indices], diagonal_indices[left_indices] - 1].set(H.reshape(-1)[left_indices])
      
      right_indices = jnp.ones((n, n), dtype=bool)
      right_indices = right_indices.at[:, -1].set(False)
      right_indices = right_indices.reshape(-1)
      A = A.at[diagonal_indices[right_indices], diagonal_indices[right_indices] + 1].set(H.reshape(-1)[right_indices])
      
      top_indices = jnp.ones((n, n), dtype=bool)
      top_indices = top_indices.at[0, :].set(False)
      top_indices = top_indices.reshape(-1)
      A = A.at[diagonal_indices[top_indices], diagonal_indices[top_indices] - n].set(V.reshape(-1)[top_indices])
      
      bottom_indices = jnp.ones((n, n), dtype=bool)
      bottom_indices = bottom_indices.at[-1, :].set(False)
      bottom_indices = bottom_indices.reshape(-1)
      A = A.at[diagonal_indices[bottom_indices], diagonal_indices[bottom_indices] + n].set(V.reshape(-1)[bottom_indices])
      
      # W, b for {+1, -1}
      W = -(A + A.T) / 2
      b = -params_b.reshape(-1)

      # translate to {0, 1}
      W = W * 4
      b = -W.sum(axis=0) * 2 + 2* b

      self.eig_val, self.eig_vec = eigh(W)
      
      if jnp.min(self.eig_val) > 0:
          self.D = 0
      else:
          self.D = -jnp.min(self.eig_val) + 1e-3
      
      self.A = jnp.sqrt(4 * (1 - 1e-3) / (jnp.max(self.eig_val) + self.D))
      self.W_ = (self.eig_vec @ jnp.diag(1/(self.eig_val + self.D)) @ self.eig_vec.T) / self.A**2
      
      self.params['dense_params'] = (W, b)

  def get_init_samples(self, rnd, num_samples: int):
    x0 = jax.random.bernoulli(
        rnd,
        shape=(num_samples,) + self.shape,
    ).astype(jnp.int32)
    return x0

  def forward(self, params, x):
    params = params['params']
    w_h = params[0][:, :-1]
    w_v = params[1][:-1, :]
    w_b = params[2]
    message = jnp.zeros_like(x)
    message = message.at[:, :-1, :].set(
        message[:, :-1, :] + (2 * x[:, 1:, :] - 1) * w_v
    )
    message = message.at[:, 1:, :].set(
        message[:, 1:, :] + (2 * x[:, :-1, :] - 1) * w_v
    )
    message = message.at[:, :, :-1].set(
        message[:, :, :-1] + (2 * x[:, :, 1:] - 1) * w_h
    )
    message = message.at[:, :, 1:].set(
        message[:, :, 1:] + (2 * x[:, :, :-1] - 1) * w_h
    )
    message = message / 2 + w_b
    loglike = (2 * x - 1) * message
    loglike = loglike.reshape(x.shape[0], -1)
    return -jnp.sum(loglike, axis=-1)

  def get_value_and_grad(self, params, x):
    x = x.astype(jnp.float32)  # int tensor is not differentiable

    def fun(z):
      loglikelihood = self.forward(params, z)
      return jnp.sum(loglikelihood), loglikelihood

    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(x)
    return loglikelihood, grad
  
  def get_value_and_grad_desnse(self, x):
    x = x.astype(jnp.float32)
    x = x.reshape(-1, np.prod(self.shape))
    W, b = self.params['dense_params']
    def fun(z):
      z = 2*z -1
      Wz = jnp.matmul(z, W)
      zWz = jnp.sum(z * Wz, axis=1)
      bTz = jnp.sum(z * b[None, :], axis=1)
      llh = 0.5 * zWz + bTz
      return jnp.sum(llh), llh
    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(x)
    grad = grad.reshape(-1, *self.shape)
    return loglikelihood, grad
  
  def get_a_Yt(self, y, alpha, sigma, t):
      a = self.params['params'][2].reshape(-1, np.prod(self.shape))
      flatten_y = y.reshape(-1, np.prod(self.shape))
      a_Yt = a + (alpha.alpha(t) / sigma) ** 2 / t * (flatten_y / alpha.alpha(t) - 0.5)
      return a_Yt
  
  def get_value_and_grad_at_t(self, model_param, z, y, alpha, sigma, t):
    flatten_z = z.astype(jnp.float32).reshape(-1, np.prod(self.shape))   
    def fun(flatten_z):
      expand_dim = int(flatten_z.shape[0] / y.shape[0])
      concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
      a_Yt = self.get_a_Yt(concat_y, alpha, sigma, t)
      log_sum_exp_term = jnp.log(1 + jnp.exp(flatten_z / self.A + a_Yt - 0.5 * self.D)).sum(-1)
      quadratic_term = -0.5 * jnp.einsum('bi,ij,bj->b', flatten_z, self.W_, flatten_z)
      llh = quadratic_term + log_sum_exp_term
      return jnp.sum(llh), llh
    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(flatten_z)
    grad = grad.reshape(-1, *self.shape)
    return loglikelihood, grad
  
  def est_func(self, model_param, z, y, alpha, sigma, t):
    flatten_z = z.astype(jnp.float32).reshape(-1, np.prod(self.shape))
    # expand_dim = int(flatten_z.shape[0] / y.shape[0])
    # concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
    a_Yt = self.get_a_Yt(y, alpha, sigma, t)
    est_val = sigmoid(flatten_z / self.A  + a_Yt - 0.5 * self.D)
    return est_val.reshape(z.shape)
  
  def est_R_pi(self, EX):
    return jnp.sqrt(jnp.sum(EX - jnp.square(EX)))
  
  def map_soln(self, x):
    return jnp.where(x > 0.5, 1, 0)


def build_model(config):
  return Ising(config.model)


if __name__ == '__main__':
    config = ml_collections.ConfigDict()
    config.shape = (4, 4)
    config.lambdaa = 1.0
    config.init_sigma = 0.1
    config.mu = 0.5
    model = Ising(config)
    rnd = random.PRNGKey(0)
    params = model.make_init_params(rnd)
    x = model.get_init_samples(rnd, 2)
    print(model.get_value_and_grad(params, x))

    model.make_init_dense_params()
    print(model.get_value_and_grad_desnse(x))

