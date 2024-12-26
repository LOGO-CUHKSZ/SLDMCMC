"""Max Clique model."""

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
  W = (Q+Q.T)/2 - 1
  return W

def make_init_dense_params(inputs):
  W, mask = inputs[0].astype(jnp.float32), inputs[1][0]
  mask_mat = jnp.outer(mask, mask)
  W = W * mask_mat
  eigvals,eigvecs = eigh(W)
  return eigvals, eigvecs, W



class MaxClique(comb_ebm.BinaryNodeCombEBM):
  """Max Clique model."""

  def __init__(self, config: ml_collections.ConfigDict):
    super().__init__(config)
    self.config = config.model
    self.max_num_nodes = self.config.max_num_nodes
    self.penalty_coeff = self.config.get('penalty', 2.0)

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
    params_list = jnp.array([
        jnp.array([W[i], jnp.tile(data[1]['mask'], (len(data[1]['mask']), 1))])
        for i, data in enumerate(data_list)
    ])
    eigvals, eigvecs, W = jax.vmap(lambda x: make_init_dense_params(x))(params_list)
    eigvals = eigvals * self.penalty_coeff
    W = W * self.penalty_coeff
    D = -jnp.min(eigvals, axis=1, keepdims=True) + 1e-1 #+ jnp.max(eigvals, axis=1, keepdims=True)
    W_inv = jnp.einsum('bij,bj,bkj->bik', eigvecs, 1/((eigvals+D)), eigvecs)
    lambda_max = (jnp.max(eigvals, axis=1, keepdims=True) + D).reshape(-1)
    for i in range(len(data_list)):
      data_list[i][1]['W'] = W[i]
      data_list[i][1]['W_inv'] = W_inv[i]
      data_list[i][1]['lambda_max'] = lambda_max[i]
      data_list[i][1]['D'] = D[i]
    return data_list

  def penalty(self, params, x):
    x = x * params['mask']
    edge_mask = params['edge_mask']
    edge_from = params['edge_from']
    edge_to = params['edge_to']
    gather2src = x[:, edge_from]
    gather2dst = x[:, edge_to]

    clique_size = jnp.sum(x, axis=1)
    total_edges_needed = clique_size * (clique_size - 1) / 2
    covered_edges = jnp.sum(gather2src * gather2dst * edge_mask, axis=1)
    penalty = self.penalty_coeff * (total_edges_needed - covered_edges)
    return penalty

  def objective(self, params, x):
    _ = params
    x = x * params['mask']
    return jnp.sum(x, axis=1)
  
  def get_b_Yt(self, y, alpha, sigma, t):
    b_Yt = (alpha.alpha(t) / sigma) ** 2 / t * (y/alpha.alpha(t) - .5)
    return b_Yt
  
  def get_value_and_grad_at_t(self, params, z, y, alpha, sigma, t):
    z = z.astype(jnp.float32)
    W_inv = params['W_inv']
    D = params['D']/params['temperature']
    b = (params['mask']+self.penalty_coeff/2).reshape(1, -1).astype(jnp.float32)
    def fun(z):
      expand_dim = int(z.shape[0] / y.shape[0])
      concat_y = jnp.concatenate([y for _ in range(expand_dim)], axis=0)
      b_Yt = self.get_b_Yt(concat_y, alpha, sigma, t)
      log_sum_exp_term = jnp.log(1+ jnp.exp(z/jnp.sqrt(params['temperature']) + b_Yt + b/params['temperature']- D/2)).sum(-1)
      quadratic_term = -0.5 * jnp.einsum('bi,ij,bj->b', z, W_inv, z)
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
    D = params['D'] /params['temperature']
    b = (params['mask']+self.penalty_coeff/2).reshape(1, -1).astype(jnp.float32)
    b_Yt = self.get_b_Yt(concat_y, alpha, sigma, t)
    est_val = sigmoid(flatten_z/jnp.sqrt(params['temperature']) + b_Yt + b/params['temperature']- D/2)
    # jax.debug.print('est val: y shape:{}, z shape: {}, byt shape: {}, D shape: {}', y.shape, z.shape, b_Yt.shape, D.shape)
    return est_val
  
  def est_R_pi(self, EX):
    return jnp.sqrt(jnp.sum(1 - jnp.square(EX)))
  
  def map_soln(self, x):
    return jnp.where(x > .5, 1, 0)
  
  def judge_logconcave(self, params, z, y, alpha, sigma, t):
    lambda_max = params['lambda_max']
    temp = params['temperature']
    b = params['mask'].reshape(1, -1).astype(jnp.float32)
    sigmoid_term = sigmoid(z/jnp.sqrt(params['temperature']) + self.get_b_Yt(y, alpha, sigma, t) + b/params['temperature']- params['D']/2)
    term = (sigmoid_term*(1-sigmoid_term)).max(-1).mean()
    judge = (temp/term - lambda_max)>0
    jax.debug.print('lambda_max: {}, alpha:{}, t:{}, alpha/t:{} temp:{}, term: {}, temp/term: {}, judge: {}', lambda_max, alpha.alpha(t), t, (alpha.alpha(t) / sigma ** 2/ t),  temp, term, temp/term, judge)
    return judge


def build_model(config):
  return MaxClique(config)
