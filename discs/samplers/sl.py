"""Stochastic Localization Sampler Class."""

from discs.common import math_util as math
from discs.samplers import abstractsampler
import jax
from jax import random, lax
import jax.numpy as jnp
import ml_collections
import pdb
from discs.common.sl_utils import *
from discs.common.sde_integrators import *
import importlib
from discs.experiment.sampling import Sampling_Experiment
import tqdm
from .mcmc import MCMCScoreEstimator

    
class ScoreEstimation(Sampling_Experiment): # TODO: discrete sampler

  def preprocess(self, model, sampler, evaluator, saver, rnd_key=0):
    rnd = jax.random.PRNGKey(rnd_key)
    params, x, state = self._initialize_model_and_sampler(rnd, model, sampler)
    if params is None:
      print('Params is NONE')
      return False
    params, x, state, breshape = self._prepare_data(params, x, state)
    compiled_fns = self._compile_fns(sampler, model, evaluator)
    return [
        compiled_fns,
        state,
        params,
        rnd,
        x,
        saver,
        evaluator,
        breshape,
        model,
    ]
  
  def _compute_chain(
      self,
      compiled_fns,
      state,
      params,
      rng,
      x,
      saver,
      evaluator,
      bshape,
      model,
  ):
    """Generates the chain of samples."""
    assert self.config.num_models == 1
    chain, samples = [], []
    fn_reshape = lambda x: jnp.reshape(x, bshape + x.shape[1:])

    stp_burnin, stp_mixing, get_hop, obj_fn, _ = compiled_fns
    # get_mapped_samples, eval_metric = self._compile_additional_fns(evaluator)
    rng = jax.random.PRNGKey(10)
    selected_chains = jax.random.choice(
        rng,
        jnp.arange(self.config.batch_size),
        shape=(self.num_saved_samples,),
        replace=False,
    )

    # burn in
    burn_in_length = int(self.config.chain_length * self.config.ess_ratio) + 1
    for step in tqdm.tqdm(range(1, burn_in_length)):
      rng = jax.random.fold_in(rng, step)
      step_rng = fn_reshape(jax.random.split(rng, math.prod(bshape)))
      new_x, state, acc = stp_burnin(
          rng=step_rng,
          x=x,
          model_param=params,
          state=state,
      )

      if (
          self.config.save_samples or self.config.get_estimation_error
      ) and step % self.config.save_every_steps == 0:
        chains = new_x.reshape(self.config.batch_size, -1)
        samples.append(chains[selected_chains])

      x = new_x

    for step in tqdm.tqdm(range(burn_in_length, 1 + self.config.chain_length)):
      rng = jax.random.fold_in(rng, step)
      step_rng = fn_reshape(jax.random.split(rng, math.prod(bshape)))
      new_x, state, acc = stp_mixing(
          rng=step_rng,
          x=x,
          model_param=params,
          state=state,
      )

      if (
          self.config.save_samples or self.config.get_estimation_error
      ) and step % self.config.save_every_steps == 0:
        chains = new_x.reshape(self.config.batch_size, -1)
        samples.append(chains[selected_chains])
      x = new_x

    chain = jnp.array(chain)
    samples = jnp.array(samples)


# def get_log_prob_and_grad(model, model_param, state):
#     """Get the log probability and gradient of the model."""
#     log_prob_and_grad = lambda x: model.get_value_and_grad(model_param, x)
#     log_prob_grad = lambda x: model.get_grad(model_param, x)[1]
#     return log_prob_and_grad, log_prob_grad


class StochasticLocalization(abstractsampler.AbstractSampler):
    """Stochastic Localization Sampler Class."""
    def __init__(self, config):
        self.config = config
        self.sample_shape = config.model.shape
        self.num_categories = config.model.num_categories
        
        # Initialize SL parameters
        self.sigma = config.sampler.sigma  # Assuming sigma is specified in the config

        # # Initialize Score Estimator params
        # self.reparametrize = False
        # self.default_step_size = 1e-5
        # self.step_size = 1e-5
        # self.use_last_mcmc_iterate = True
        # self.last_mcmc_iterate = None
        # self.return_nabla_log_p_t = False
        # self.n_mcmc_samples = config.sampler.n_mcmc_steps
        # self.keep_mcmc_length = self.n_mcmc_samples if int(0.5 * config.sampler.n_mcmc_steps) < 0 else int(0.5 * config.sampler.n_mcmc_steps)
        # self.n_mcmc_chains = 4
        # self.target_acceptance = 0.75
        # self.use_gradient_observable = False






        
        # TODO: need to fix the jit compilation issues
        mc_est = MCMCScoreEstimator(
            reparametrize=False,
            use_gradient_observable=False,
            step_size=1e-5,
            n_mcmc_samples=config.sampler.n_mcmc_steps,
            n_mcmc_chains=4,
            keep_mcmc_length=int(0.5 * config.sampler.n_mcmc_steps)
        )
        self.score_est  = lambda y_k, t_k, sigma, alpha, model_param: mc_est.__call__(y_k, t_k, sigma, alpha, model_param)
        
        # Define alpha
        algorithm_name = config.sampler.algorithm_name
        if config.sampler.algorithm_name == 'classic':
            self.alpha = AlphaClassic()
            self.epsilon, self.epsilon_end, self.T = config.sampler.epsilon, 0.0, config.sampler.T
        elif config.sampler.algorithm_name == 'geometric_1_1':
            self.alpha = AlphaGeometric(a=1.0, b=1.0)
            self.epsilon, self.epsilon_end, self.T = config.sampler.epsilon, config.sampler.epsilon_end, 1.0
        elif config.sampler.algorithm_name == 'geometric_2_1':
            self.alpha = AlphaGeometric(a=2.0, b=1.0)
            self.epsilon, self.epsilon_end, self.T = config.sampler.epsilon, config.sampler.epsilon_end, 1.0
        else:
            raise ValueError('Alpha type {} not supported.'.format('_'.join(algorithm_name.split('_')[2:])))
        
        if not self.alpha.is_finite_time:
            self.epsilon_end = 0.0

        if config.sampler.use_snr_discretization:
            def log_g_sq(t): return 2. * jnp.log(self.alpha.g(t))
            def log_g_sq_inv(t): return self.alpha.g_inv(jnp.exp(t / 2.))
            self.ts = make_time_discretization_from_snr(log_g_sq=log_g_sq, log_g_sq_inv=log_g_sq_inv, T=config.sampler.T, K=config.sampler.K,
                                                eps_start=self.epsilon, eps_end=self.epsilon_end)
        else:
            split_in_middle = self.alpha.is_finite_time
            log_start = config.sampler.use_logarithmic_discretization
            log_end = config.sampler.use_logarithmic_discretization and self.alpha.is_finite_time
            self.ts = make_time_discretization(T=config.sampler.T, K=config.sampler.K, eps_start=self.epsilon, eps_end=self.epsilon_end,
                                        split_in_middle=split_in_middle, log_start=log_start, log_end=log_end)

        # Select the SDE solver
        if config.sampler.score_type == 'nabla_log_p_t':
            self.sde_solver_step = integration_step_nabla_log_p_t
        elif config.sampler.score_type == 'mc':
            self.sde_solver_step = integration_step_mc_est
        elif config.sampler.score_type == 'mc_grad':
            self.sde_solver_step = integration_step_mc_est_grad
        elif config.sampler.score_type == 'mc_reparam':
            self.sde_solver_step = integration_step_mc_est_reparam
        elif config.sampler.score_type == 'mc_grad_reparam':
            self.sde_solver_step = integration_step_mc_est_grad_reparam
        else:
            raise NotImplementedError(f'Score type {config.sampler.score_type} not supported.')
        
    def reset(self):
        """Reset the step size adaptation and the last mcmc iterate"""
        self.step_size = self.default_step_size
        self.last_mcmc_iterate = None

    def make_init_state(self, rng):
        """Init sampler state."""
        # Initialize the state. This might involve sampling an initial distribution.
        state = super().make_init_state(rng)
        state['sde_step'] = jnp.zeros(shape=(), dtype=jnp.int32)
        return state

    def update_sampler_state(self, sampler_state):
        """Update sampler state."""
        # Update logic, likely using superclass methods if needed
        sampler_state = super().update_sampler_state(sampler_state)
        sampler_state['sde_step'] = sampler_state['sde_step'] + 1
        return sampler_state

    def step(self, model, rng, x, model_param, state, x_mask=None):
        """Perform one step of SDE integration."""
        _ = x_mask  # Not used here by default

        # Initialize y from passed sample
        y = jnp.copy(x)
        
        # Calculate score using the provided estimator
        def nabla_log_p_t(y, t, sigma, alpha):
            return get_nabla_log_pt_from_mc_est(
                self.score_est, 
                self.config.sampler.score_type, 
                y, t, sigma, alpha, model_param
            )
        
        # Manage randomness with JAX's PRNG keys
        rng, subkey = random.split(rng)
        
        # Solve the SDE with selected step size
        k = state['sde_step']
        y = self.sde_solver_step(
            y, 
            self.score_est, 
            self.ts[k + 1], 
            self.ts[k], 
            self.sigma, 
            self.alpha, 
            model_param,
            self.config.sampler.use_exponential_integrator, 
            subkey
        )
        print('update state')
        new_state = self.update_sampler_state(state)
        final_index = len(self.ts) - 1  # Index of the final time step

        # Define the function for the "if" branch (k == final_index)
        def if_final_step(_):
            ret = y + jnp.square(self.sigma) * self.ts[-1] * nabla_log_p_t(y, self.ts[-1], self.sigma, self.alpha)
            return ret / self.alpha.alpha(self.ts[-1]), new_state, None

        # Define the function for the "else" branch (k != final_index)
        def else_not_final_step(_):
            return y, new_state, None

        # Use lax.cond for the conditional logic without causing Tracer errors
        return lax.cond(k == final_index, if_final_step, else_not_final_step, None)
    

def build_sampler(config):
    return StochasticLocalization(config)