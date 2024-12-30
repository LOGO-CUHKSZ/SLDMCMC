"""Max Independent Set model."""

from discs.models import comb_ebm
import jax.numpy as jnp
import ml_collections
import jax


class MIS(comb_ebm.BinaryNodeCombEBM):
  """Max Independent Set model."""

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
    return penalty

  def objective(self, params, x):
    _ = params
    x = x * params['mask']
    return jnp.sum(x, axis=1) #* self.scale_factor_obj
  
  # def evaluate(self, params, x):
  #   x = x.astype(jnp.float32)
  #   obj = self.objective(params, x)
  #   penalty = self.penalty(params, x)
  #   violation = penalty / self.penalty_coeff
  #   min_vio_idx = jnp.argmin(violation)
  #   min_vio = jnp.min(violation)
  #   min_vio_obj = obj[min_vio_idx]

  #   max_vio_idx = jnp.argmax(violation)
  #   max_vio = jnp.max(violation)
  #   max_vio_obj = obj[max_vio_idx]

  #   res = obj-penalty
  #   best_res_idx = jnp.argmax(res)
  #   best_res_vio = violation[best_res_idx]
  #   best_res_obj = obj[best_res_idx]
  #   jax.debug.print('min_vio:{}, min_vio_obj:{}, max_vio:{}, max_vio_obj:{}, best_res_vio:{}, best_res_obj:{}, best_res:{}', min_vio, min_vio_obj, max_vio, max_vio_obj, best_res_vio, best_res_obj, res[best_res_idx])
  #   return res

  def get_value_and_grad_sl(self, params, x, y, alpha, sigma, t):
    x = x.astype(jnp.float32)  # int tensor is not differentiable

    def fun(z):
      loglikelihood = self.forward(params, z)
      z = z * params['mask']
      sl_term = ((alpha.alpha(t)/sigma) ** 2/ t * (y/alpha.alpha(t) - .5) * z).sum(-1)
      loglikelihood = loglikelihood + sl_term
      return jnp.sum(loglikelihood), loglikelihood

    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(x)
    return loglikelihood, grad
  
  def est_R_pi(self, EX):
    return jnp.sqrt(jnp.sum(1 - jnp.square(EX)))
  
  def map_soln(self, x):
    return jnp.where(x > .5, 1, 0)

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
