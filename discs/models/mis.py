"""Max Independent Set model."""

from discs.models import comb_ebm
import jax.numpy as jnp
import ml_collections
from jax.scipy.linalg import eigh
from jax.nn import sigmoid
import numpy as np
import jax

def get_W(inputs, max_num_nodes):
  edge_from, edge_to = inputs[0].astype(jnp.int32), inputs[1].astype(jnp.int32)
  Q = jnp.zeros((max_num_nodes, max_num_nodes))
  Q = Q.at[edge_from, edge_to].set(1)
  Q = Q.at[edge_to, edge_from].set(1)
  W = -(Q+Q.T)/2
  return W

def make_init_dense_params(inputs):
  W, mask = inputs[0].astype(jnp.float32), inputs[1][0]
  mask_mat = jnp.outer(mask, mask)
  W = W * mask_mat
  eigvals,eigvecs = eigh(W)
  return eigvals, eigvecs, W


class MIS(comb_ebm.BinaryNodeCombEBM):
  """Max Independent Set model."""

  def __init__(self, config: ml_collections.ConfigDict):
    super().__init__(config)
    self.config = config.model
    self.max_num_nodes = self.config.max_num_nodes
    self.penalty_coeff = self.config.get('penalty', 2.0)
    self.scale_factor_obj = 150 # 10 for 0.05, 20 for 0.1, 60 for 0.25
    self.scale_factor_constraint = 1.2

  def make_init_params(self, rng):
    try:
      data_list = next(self.datagen)
    except:
      return None
    params_list = jnp.array([
        jnp.array([data[1]['edge_from'], data[1]['edge_to']])
        for data in data_list
    ])
    max_num_nodes = 800#np.max(jnp.array([max(jnp.max(param[0]), jnp.max(param[1])) + 1 for param in params_list])).astype(jnp.int32)
    W = jax.vmap(lambda x: get_W(x, max_num_nodes))(params_list)
    W = W * self.scale_factor_constraint * self.penalty_coeff
    params_list = jnp.array([
        jnp.array([W[i], jnp.tile(data[1]['mask'], (len(data[1]['mask']), 1))])
        for i, data in enumerate(data_list)
    ])
    eigvals, eigvecs, W = jax.vmap(lambda x: make_init_dense_params(x))(params_list)
    # jax.debug.breakpoint()
    D = -jnp.min(eigvals, axis=1, keepdims=True) + 100 #+ jnp.max(eigvals, axis=1, keepdims=True)

    # preconditioning
    A_inv = jnp.einsum('bij,bj,bkj->bik', eigvecs, jnp.sqrt(eigvals+D), eigvecs)

    # W_inv = jnp.einsum('bij,bj,bkj->bik', eigvecs, 1/((eigvals+D)), eigvecs)
    lambda_max = (jnp.max(eigvals, axis=1, keepdims=True) + D).reshape(-1)
    for i in range(len(data_list)):
      data_list[i][1]['W'] = W[i]
      # data_list[i][1]['W_inv'] = W_inv[i]
      data_list[i][1]['A_inv'] = A_inv[i]

      data_list[i][1]['lambda_max'] = lambda_max[i]
      data_list[i][1]['D'] = D[i]
    return data_list

  def penalty(self, params, x):
    x = x * params['mask']
    edge_from = params['edge_from']
    edge_to = params['edge_to']
    edge_mask = params['edge_mask']

    gather2src = x[:, edge_from]
    gather2dst = x[:, edge_to]

    violation = gather2src * gather2dst * edge_mask
    penalty = self.penalty_coeff * jnp.sum(violation, axis=1)
    # jax.debug.print('violations: {}', jnp.sum(violation, axis=1).mean())
    return penalty

  def objective(self, params, x):
    _ = params
    x = x * params['mask']
    return jnp.sum(x, axis=1) #* self.scale_factor_obj
  
  def forward(self, params, x):
    x = x.astype(jnp.float32)
    obj = self.objective(params, x) - self.penalty(params, x)
    return obj / params['temperature']
  
  def evaluate(self, params, x):
    x = x.astype(jnp.float32)
    obj = self.objective(params, x)
    penalty = self.penalty(params, x)
    violation = penalty / self.penalty_coeff
    min_vio_idx = jnp.argmin(violation)
    min_vio = jnp.min(violation)
    min_vio_obj = obj[min_vio_idx]

    max_vio_idx = jnp.argmax(violation)
    max_vio = jnp.max(violation)
    max_vio_obj = obj[max_vio_idx]

    res = obj-penalty
    best_res_idx = jnp.argmax(res)
    best_res_vio = violation[best_res_idx]
    best_res_obj = obj[best_res_idx]
    jax.debug.print('min_vio:{}, min_vio_obj:{}, max_vio:{}, max_vio_obj:{}, best_res_vio:{}, best_res_obj:{}, best_res:{}', min_vio, min_vio_obj, max_vio, max_vio_obj, best_res_vio, best_res_obj, res[best_res_idx])
    return res
  
  def get_b_Yt(self, y, alpha, sigma, t):
    b_Yt = (alpha.alpha(t) / sigma) ** 2 / t * (y/alpha.alpha(t) - .5)
    return b_Yt
  
  def get_value_and_grad_at_t(self, params, z, y, alpha, sigma, t):
    z = z.astype(jnp.float32)
    # W_inv = params['W_inv']
    D = params['D']  /params['temperature']
    A_inv = params['A_inv']  / jnp.sqrt(params['temperature'])
    b = (params['mask']).reshape(1, -1).astype(jnp.float32) * self.scale_factor_obj
    # jax.debug.breakpoint()
    def fun(z):
      expand_dim = int(z.shape[0] / y.shape[0])
      concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
      b_Yt = self.get_b_Yt(concat_y, alpha, sigma, t)
      log_sum_exp_term = jnp.log(1+ jnp.exp((z@A_inv.T+ b_Yt + b/params['temperature']- D/2))).sum(-1)
      quadratic_term = -0.5 * jnp.square(z).sum(-1) #jnp.einsum('bi,ij,bj->b', z, W_inv, z)
      llh = quadratic_term + log_sum_exp_term
      # jax.debug.print('get grad: y shape:{}, z shape: {}, byt shape: {}, log_sum_exp_term shape: {}, quadratic shape: {}, D shape: {}', y.shape, z.shape, b_Yt.shape, log_sum_exp_term.shape, quadratic_term.shape, D.shape)
      return jnp.sum(llh), llh
    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(z)
    return loglikelihood, grad
  
  def est_func(self, params, z, y, alpha, sigma, t):
    z = z.astype(jnp.float32)
    flatten_z = z.reshape(-1, *(y.shape[1:]))
    expand_dim = int(flatten_z.shape[0] / y.shape[0])
    concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
    A_inv = params['A_inv'] / jnp.sqrt(params['temperature'])
    D = params['D'] /params['temperature']
    b = (params['mask']).reshape(1, -1).astype(jnp.float32) * self.scale_factor_obj
    b_Yt = self.get_b_Yt(concat_y, alpha, sigma, t)
    est_val = sigmoid(flatten_z@A_inv + b_Yt + b/params['temperature']- D/2)
    # jax.debug.breakpoint()

    # jax.debug.print('est val: y shape:{}, z shape: {}, byt shape: {}, D shape: {}', y.shape, z.shape, b_Yt.shape, D.shape)
    return est_val
  
  def est_R_pi(self, EX):
    return jnp.sqrt(jnp.sum(1 - jnp.square(EX)))
  
  def map_soln(self, x):
    return jnp.where(x > .5, 1, 0)
  
  def judge_logconcave(self, params, z, y, alpha, sigma, t):
    lambda_max = params['lambda_max']
    temp = params['temperature']
    A_inv = params['A_inv'] / jnp.sqrt(params['temperature'])
    D = params['D']/params['temperature']
    b = (params['mask']).reshape(1, -1).astype(jnp.float32) * self.scale_factor_obj
    sigmoid_term = sigmoid((z@A_inv.T + self.get_b_Yt(y, alpha, sigma, t) + b/params['temperature']- D/2))
    term = (sigmoid_term*(1-sigmoid_term)).max(-1).mean()
    judge = (temp/term - lambda_max)>0
    jax.debug.print('lambda_max: {}, alpha:{}, t:{}, alpha/t:{} temp:{}, term: {}, temp/term: {}, judge: {}', lambda_max, alpha.alpha(t), t, (alpha.alpha(t) / sigma ** 2/ t),  temp, term, temp/term, judge)
    # jax.debug.breakpoint()
    return judge

  def logratio_in_neighborhood(self, params, x):
    edge_from = params['bidir_edge_from']
    edge_to = params['bidir_edge_to']

    gather2dst = x[:, edge_to]
    diff_penalty = self.penalty_coeff * gather2dst
    diff_arr = jnp.zeros(x.shape, dtype=diff_penalty.dtype)
    diff_arr = diff_arr.at[jnp.expand_dims(jnp.arange(x.shape[0]), axis=1),
                           edge_from].add(diff_penalty)

    sign = (1 - x * 2) * params['mask']
    logratio = (sign - sign * diff_arr) / params['temperature']
    logratio = logratio * params['mask'] + -1e9 * (1 - params['mask'])
    return logratio, 1, self.get_neighbor_fn


def build_model(config):
  return MIS(config)
