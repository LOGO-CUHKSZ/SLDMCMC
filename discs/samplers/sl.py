"""Stochastic Localization Sampler Class."""

from discs.samplers import abstractsampler
import jax
from jax import random, lax
import jax.numpy as jnp
from discs.common.sl_utils import *
import importlib
from ml_collections import config_dict
import functools


class StochasticLocalization(abstractsampler.AbstractSampler):
    """Stochastic Localization Sampler Class."""
    def __init__(self, config):
        self.config = config
        self.sample_shape = config.model.shape
        self.num_categories = config.model.num_categories
        
        # Define the discrete MCMC algorithm
        general_config = dict(
            model=dict(
            ),
            sampler=dict(
            ),
            experiment=dict(
            )
        )
        general_config = config_dict.ConfigDict(general_config)
        general_config.model.update(config.model)
        general_config.experiment.update(config.experiment)

        sampler_mod = importlib.import_module('discs.samplers.%s' % config.sampler.dmcmc_name)
        samper_config = importlib.import_module('discs.samplers.configs.%s_config' % config.sampler.dmcmc_name).get_config()
        general_config.sampler.update(samper_config)
        self.dmcmc_sampler = sampler_mod.build_sampler(general_config)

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

        if self.alpha.is_finite_time:
            self.T = self.alpha.T
        else:
            self.epsilon_end = 0.0

        if config.sampler.use_snr_discretization:
            def log_g_sq(t): return 2. * jnp.log(self.alpha.g(t))
            def log_g_sq_inv(t): return self.alpha.g_inv(jnp.exp(t / 2.))
            self.ts = make_time_discretization_from_snr(log_g_sq=log_g_sq, log_g_sq_inv=log_g_sq_inv, T=self.T, K=config.sampler.K,
                                                eps_start=self.epsilon, eps_end=self.epsilon_end)
        else:
            split_in_middle = self.alpha.is_finite_time
            log_start = config.sampler.use_logarithmic_discretization
            log_end = config.sampler.use_logarithmic_discretization and self.alpha.is_finite_time
            self.ts = make_time_discretization(T=self.T, K=config.sampler.K, eps_start=self.epsilon, eps_end=self.epsilon_end,
                                        split_in_middle=split_in_middle, log_start=log_start, log_end=log_end)
    def make_init_state(self, rng):
        """Init sampler state."""
        # Initialize the state. This might involve sampling an initial distribution.
        state = super().make_init_state(rng)
        state['sde_step'] = jnp.zeros(shape=(), dtype=jnp.int32)
        state['last_mcmc_iterate'] = jnp.zeros((self.config.experiment.batch_size, *self.sample_shape))
        state['initizalized'] = False
        state['sigma'] = 100 * jnp.ones(shape=(), dtype=jnp.float32)
        state['dmcmc_state'] = self.dmcmc_sampler.make_init_state(rng)
        return state

    def update_sampler_state(self, sampler_state, dmcmc_state, last_mcmc_iterate, sigma):
        """Update sampler state."""
        # Update logic, likely using superclass methods if needed
        sampler_state = super().update_sampler_state(sampler_state)
        sampler_state['sde_step'] = sampler_state['sde_step'] + 1
        sampler_state['dmcmc_state'] = dmcmc_state
        sampler_state['last_mcmc_iterate'] = last_mcmc_iterate
        sampler_state['initizalized'] = True
        sampler_state['sigma'] = sigma
        return sampler_state

    def step(self, model, rng, x, model_param, state, x_mask=None):
        """Perform one step of SDE integration."""
        _ = x_mask  # Not used here by default
        k = state['sde_step']
        sigma = state['sigma']

        # Initialize y: if k == 0, need special initialization, else copy x
        def init(_):
            y = jnp.zeros_like(x,dtype=jnp.float32) #self.alpha.alpha(self.ts[k])/2 * jnp.ones_like(x)
            return y
        def init(_):
            return jnp.asarray(x, dtype=jnp.float32)
        y = lax.cond(jnp.logical_not(state['initizalized']), init, init, None)
        dmcmc_state = state['dmcmc_state']
        x0 = state['last_mcmc_iterate']
        rng, subkey_dmcmc_sampling, subkey_sde_int = random.split(rng, 3)        

        # sample from p(X|Yt) by discrete MCMC
        # compile dmcmc_sampler
        dmcmc_step_fn = functools.partial(self.dmcmc_sampler.step, model=model)
        model.get_value_and_grad = functools.partial(model.get_value_and_grad_sl, y=y, alpha=self.alpha, sigma=sigma, t=self.ts[k])

        def dmcmc_sampling(rng_key, x, state):
            n_steps = self.config.sampler.n_mcmc_steps
            xs = jnp.zeros((n_steps, *x.shape))

            def dmcmc_step(carry, i):
                xs, x, state, rng_key = carry
                rng_key, subkey = jax.random.split(rng_key)
                new_x, state, _ = dmcmc_step_fn(
                    rng=subkey,
                    x=x,
                    model_param=model_param,
                    state=state,
                    x_mask=model_param['mask'],
                )
                new_x = jnp.asarray(new_x, dtype=jnp.float32)
                xs = xs.at[i].set(new_x)
                return (xs, new_x, state, rng_key), None
            
            carry = (xs, x, state, rng_key)
            carry, _ = jax.lax.scan(dmcmc_step, carry, jnp.arange(n_steps))
            xs, new_x, state, _ = carry
            return xs, new_x,  state
        
        xs, last_mcmc_iterate, dmcmc_state = dmcmc_sampling(subkey_dmcmc_sampling, x0, dmcmc_state)
        est_vals_mean = xs.mean(0)

        # # estimate the sigma at the first step
        # def estimate_sigma(_):
        #     EX = est_vals_mean.mean(axis=0).reshape(-1)
        #     R_pi = model.est_R_pi(EX)
        #     return R_pi/int(np.sqrt(np.prod(self.sample_shape)))
        # def not_estimate_sigma(_):
        #     return sigma
        # sigma = lax.cond(k == 0, estimate_sigma, not_estimate_sigma, None)
        # jax.debug.print("sigma: {}", sigma)

        # SDE Integration
        delta = self.ts[k + 1] - self.ts[k]

        def exponential_integrator_case(_):
            y_k_p_1 = y + (self.alpha.alpha(self.ts[k + 1]) - self.alpha.alpha(self.ts[k])) * est_vals_mean
            new_y = y_k_p_1 + sigma * jnp.sqrt(delta) * random.normal(subkey_sde_int, shape=y.shape)
            return new_y

        def euler_maruyama_case(_):
            y_k_p_1 = y + delta * self.alpha.alpha_dot(self.ts[k]) * est_vals_mean
            new_y = y_k_p_1 + sigma * jnp.sqrt(delta) * random.normal(subkey_sde_int, shape=y.shape)
            return new_y

        y = lax.cond(self.config.sampler.use_exponential_integrator, 
                     lambda _: exponential_integrator_case(_),
                     lambda _: euler_maruyama_case(_), operand=None)
                     
        # Update the state
        new_state = self.update_sampler_state(state, dmcmc_state, last_mcmc_iterate, sigma)
        return y, new_state, est_vals_mean
        # return y, model.map_soln(y/self.alpha.alpha(self.ts[k + 1])), new_state, est_vals_mean

def build_sampler(config):
    return StochasticLocalization(config)