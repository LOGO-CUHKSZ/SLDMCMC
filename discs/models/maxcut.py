"""Maxcut model."""

from discs.models import comb_ebm
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
from jax.nn import tanh
from jax.scipy.linalg import eigh

def make_init_dense_params(inputs, max_num_nodes):
  edge_from, edge_to, edge_weights = inputs[0].astype(jnp.int32), inputs[1].astype(jnp.int32), inputs[2]
  Q = jnp.zeros((max_num_nodes, max_num_nodes))
  Q = Q.at[edge_from, edge_to].set(-edge_weights/2)
  Q = Q.at[edge_to, edge_from].set(-edge_weights/2)
  W = Q
  # W = -(Q + Q.T)/2
  eigvals,eigvecs = eigh(W)
  # b = 0#2 * jnp.sum(W, axis=0)
  return eigvals, eigvecs, W


class Maxcut(comb_ebm.BinaryNodeCombEBM):
  """Maxcut model."""

  def __init__(self, config: ml_collections.ConfigDict):
    super().__init__(config)
    self.config = config.model
    self.max_num_nodes = self.config.max_num_nodes
    self.scale_factor = 1

  def make_init_params(self, rng):
    try:
      data_list = next(self.datagen)
    except:
      return None
    params_list = jnp.array([
        jnp.array([data[1]['edge_from'], data[1]['edge_to'], data[1]['edge_weight']])
        for data in data_list
    ])
    max_num_nodes = 300# np.max(jnp.array([max(jnp.max(param[0]), jnp.max(param[1])) + 1 for param in params_list])).astype(jnp.int32)
    eigvals, eigvecs, W = jax.vmap(lambda x: make_init_dense_params(x, max_num_nodes))(params_list)
    eigvals = eigvals/self.scale_factor
    D = -jnp.min(eigvals, axis=1, keepdims=True) + 1e-1
    W_inv = jnp.einsum('bij,bj,bkj->bik', eigvecs, 1/((eigvals+D)), eigvecs)
    lambda_max = (jnp.max(eigvals, axis=1, keepdims=True) + D).reshape(-1)
    # jax.debug.breakpoint()
    # # # the choice of A and D is very important
    # # D = jnp.where(jnp.min(eigvals, axis=1, keepdims=True) > 0, 
    # #           0., 
    # #           -jnp.min(eigvals, axis=1, keepdims=True) + 1e-3) 
    # # A = jnp.sqrt(4 * (1 - 1e-3) / (jnp.max(eigvals,axis=1, keepdims=True) + D))
    # # A = 1/(jnp.max(eigvals, axis=1, keepdims=True)+D)**(.25)/2

    # # for i in range(len(data_list)):
    # #   data_list[i][1]['W_init'] = W_init[i]
    # #   # data_list[i][1]['A_init'] = A[i]
    # #   data_list[i][1]['D_init'] = D[i]
    # #   # data_list[i][1]['W_init'] = eigvals[i]
    # #   # data_list[i][1]['eigvecs'] = eigvecs[i]
    # #   data_list[i][1]['a'] = a[i]


    # # D = 1 - 1e-3 - eigvals
    for i in range(len(data_list)):
      # data_list[i][1]['W_init'] = W_init[i]
      # data_list[i][1]['A_init'] = A[i]
      # data_list[i][1]['D_init'] = D[i]
      data_list[i][1]['W_inv'] = W_inv[i]
      # data_list[i][1]['eigvecs'] = eigvecs[i]
      # data_list[i][1]['b'] = b[i]
      # data_list[i][1]['W'] = W[i]
      data_list[i][1]['lambda_max'] = lambda_max[i]
    return data_list


  def get_init_samples(self, rng, num_samples):
    return jax.random.bernoulli(
        key=rng, p=0.5, shape=(num_samples, self.max_num_nodes)
    ).astype(jnp.int32)

  def objective(self, params, x):
    edge_from = params['edge_from']
    edge_to = params['edge_to']
    edge_weights = params['edge_weight'][None]
    x = x * 2 - 1
    gather2src = x[:, edge_from]
    gather2dst = x[:, edge_to]
    is_cut = (1 - gather2src * gather2dst) / 2.0
    cut_weight = jnp.sum(is_cut * edge_weights, axis=1)
    return cut_weight#/self.scale_factor
  
  def get_b_Yt(self, y, alpha, sigma, t):
    b_Yt = alpha.alpha(t) / sigma ** 2 / t * y
    return b_Yt
  
  def get_value_and_grad_at_t(self, params, z, y, alpha, sigma, t):
    z = z.astype(jnp.float32)
    # WD_inv = 1/ (params['temperature'] - 1e-6) #1/ self.precond_num #* (params['temperature']**.5)
    # D = params['D_init'] /params['temperature']
    W_inv = params['W_inv']
    def fun(z):
      expand_dim = int(z.shape[0] / y.shape[0])
      concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
      b_Yt = self.get_b_Yt(concat_y, alpha, sigma, t)
      log_sum_exp_term = jax.scipy.special.logsumexp(jnp.stack([z/jnp.sqrt(params['temperature']) + b_Yt, -z/jnp.sqrt(params['temperature']) - b_Yt], axis=-1),axis=-1).sum(-1)
      # jax.debug.print('log_sum_exp_term:{}', log_sum_exp_term)
      # log_sum_exp_term = jnp.log(jnp.exp(z + b_Yt) + jnp.exp(-z - b_Yt)).sum(-1)
      quadratic_term = -0.5 * jnp.einsum('bi,ij,bj->b', z, W_inv, z)
      llh = quadratic_term + log_sum_exp_term
      return jnp.sum(llh), llh
    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(z)
    # x = jax.random.normal(jax.random.PRNGKey(0), z.shape)
    # normal_llh = self.forward(params, x)
    # W = params['W']
    # x = x * 2 - 1
    # my_llh =jnp.einsum('bi,ij,bj->b', x, W/2, x) - jnp.einsum('bi,ij,bj->b', jnp.ones_like(x), W/2, jnp.ones_like(x))
    # jax.debug.breakpoint()
    return loglikelihood, grad
  
  def est_func(self, params, z, y, alpha, sigma, t):
    z = z.astype(jnp.float32)
    flatten_z = z.reshape(-1, *(y.shape[1:]))
    expand_dim = int(flatten_z.shape[0] / y.shape[0])
    concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
    # D = params['D_init'] /params['temperature']
    b_Yt = self.get_b_Yt(concat_y, alpha, sigma, t)
    est_val = tanh(flatten_z/jnp.sqrt(params['temperature']) + b_Yt)
    return est_val
  
  def est_R_pi(self, EX):
    return jnp.sqrt(jnp.sum(1 - jnp.square(EX)))
  
  def map_soln(self, x):
    return (jnp.where(x > 0, 1, -1) + 1)/2
  
  def judge_logconcave(self, params, z, y, alpha, sigma, t):
    lambda_max = params['lambda_max']
    temp = params['temperature']
    term = (jnp.square(1/jnp.cosh(z/jnp.sqrt(params['temperature']) + alpha.alpha(t) / sigma ** 2 / t * y)).max(-1)).mean()
    judge = (temp/term - lambda_max)>0
    jax.debug.print('lambda_max: {}, alpha:{}, t:{}, alpha/t:{} temp:{}, term: {}, temp/term: {}, judge: {}', lambda_max, alpha.alpha(t), t, (alpha.alpha(t) / sigma ** 2/ t),  temp, term, temp/term, judge)
    return judge


  def logratio_in_neighborhood(self, params, x):
    edge_from = params['bidir_edge_from']
    edge_to = params['bidir_edge_to']
    edge_weights = params['bidir_edge_weight'][None]

    gather2src = x[:, edge_from]
    gather2dst = x[:, edge_to]
    is_cut = (gather2src - gather2dst) ** 2
    cut_weight = (
        jnp.sum(is_cut * edge_weights, axis=1) / 2.0 / params['temperature']
    )
    diff_weight = edge_weights * (1 - 2 * gather2dst)
    diff_arr = jnp.zeros(x.shape, dtype=edge_weights.dtype)
    diff_arr = diff_arr.at[
        jnp.expand_dims(jnp.arange(x.shape[0]), axis=1), edge_from
    ].add(diff_weight)
    sign = 1 - x * 2
    logratio = diff_arr * sign / params['temperature']
    return cut_weight, logratio, 1, self.get_neighbor_fn


def build_model(config):
  return Maxcut(config)
