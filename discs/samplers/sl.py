"""Stochastic Localization Sampler Class."""

from discs.samplers import abstractsampler
import jax
from jax import random, lax
import jax.numpy as jnp
from discs.common.sl_utils import *
import importlib
from ml_collections import config_dict
import functools
import numpy as np
import optax
from copy import copy


def compute_mean(xs, x, beta, step):
    return (step * xs + x)/(step + 1)

def compute_mean_exp(xs, x, step, beta):
    return (beta * xs + (1 - beta) * x)/(1 - beta**(step + 1))

def update_temperature(params, schedule, step):
    model_param = copy(params)
    model_param['temperature'] = schedule(step)
    return model_param


def get_mcmc_steps_schedule(
    K: int, 
    N: int, 
    N_min: int,
    decay_rate: float = 0.1,
) -> jnp.ndarray:

    assert N >= N_min * K, "N must be greater than N_min * T"
    
    rate_factors = jnp.arange(K)/K
    decay_multipliers = decay_rate ** rate_factors
    
    remaining_steps = N - N_min * K
    init_value = remaining_steps / decay_multipliers.sum()
    
    schedule = N_min + init_value * decay_multipliers
    
    schedule_int = jnp.floor(schedule)
    remainder = N - schedule_int.sum()
    
    indices = jnp.argsort(schedule - schedule_int)[-int(remainder):]
    schedule_int = schedule_int.at[indices].add(1)
    
    return jnp.asarray(schedule_int, dtype=jnp.int32)


class StochasticLocalization(abstractsampler.AbstractSampler):
    """Stochastic Localization Sampler Class."""
    def __init__(self, config):
        self.config = config
        self.sample_shape = config.model.shape
        self.num_categories = config.model.num_categories

        if config.experiment.evaluator == 'co_eval':
            self.update_temperature = update_temperature
            steps = config.experiment.chain_length
            if config.experiment.t_schedule == 'constant':
                self.schedule = lambda step: step * 0 + config.experiment.init_temperature
            elif config.experiment.t_schedule == 'linear':
                self.schedule = optax.linear_schedule(
                    config.experiment.init_temperature, config.experiment.final_temperature, steps
                )
            elif config.experiment.t_schedule == 'exp_decay':
                self.schedule = optax.exponential_decay(
                    config.experiment.init_temperature,
                    steps,
                    config.experiment.decay_rate,
                    end_value=config.experiment.final_temperature,
                )
            else:
                raise ValueError('Unknown schedule %s' % config.t_schedule)
        else:
            self.update_temperature = lambda x, y, z: x
            self.schedule = None
        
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

        # if config.sampler.mean_estimator == 'naive':
        #     self.compute_mean = compute_mean
        # elif config.sampler.mean_estimator == 'exp':
        #     self.compute_mean = compute_mean_exp
        # else:    
        #     raise ValueError('Mean estimator {} not supported.'.format(config.sampler.mean_estimator))
        # self.beta = config.sampler.beta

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
            self.ts = make_time_discretization_from_snr(log_g_sq=log_g_sq, log_g_sq_inv=log_g_sq_inv, T=self.T, K=config.sampler.K ,
                                                eps_start=self.epsilon, eps_end=self.epsilon_end)
        else:
            split_in_middle = self.alpha.is_finite_time
            log_start = config.sampler.use_logarithmic_discretization
            log_end = config.sampler.use_logarithmic_discretization and self.alpha.is_finite_time
            self.ts = make_time_discretization(T=self.T, K=config.sampler.K, eps_start=self.epsilon, eps_end=self.epsilon_end,
                                        split_in_middle=split_in_middle, log_start=log_start, log_end=log_end)
        
        self.dmcmc_steps = np.ceil((config.experiment.chain_length - config.sampler.init_y_ula_step * config.sampler.mcmc_steps_in_ula) / config.sampler.K).astype(int)

        self.init_y_est_mean_steps = int(config.sampler.mcmc_steps_in_ula * config.sampler.mcmc_sample_ratio)
        self.dmcmc_est_mean_steps = int(self.dmcmc_steps * config.sampler.mcmc_sample_ratio)
        # self.mcmc_steps = get_mcmc_steps_schedule(config.sampler.K, config.experiment.chain_length - self.init_y_steps, config.sampler.min_mcmc_steps, config.sampler.mcmc_step_decay_rate)
        # jax.debug.breakpoint()

    def make_init_state(self, rng):
        """Init sampler state."""
        # Initialize the state. This might involve sampling an initial distribution.
        state = super().make_init_state(rng)
        state['sde_step'] = jnp.zeros(shape=(), dtype=jnp.int32)
        if self.config.experiment.evaluator == 'co_eval' and  self.config.model.num_models >= jax.local_device_count():
            state['last_mcmc_iterate'] = jnp.zeros((self.config.experiment.batch_size, *self.sample_shape))
        else:
            state['last_mcmc_iterate'] = jnp.zeros((self.config.experiment.batch_size// jax.local_device_count(), *self.sample_shape))
        state['last_est_vals_mean'] = jnp.zeros_like(state['last_mcmc_iterate'])
        state['initizalized'] = False
        state['sigma'] = self.config.sampler.sigma * jnp.ones(shape=(), dtype=jnp.float32)
        state['dmcmc_state'] = self.dmcmc_sampler.make_init_state(rng)
        return state

    def update_sampler_state(self, sampler_state, dmcmc_state, last_mcmc_iterate, est_vals_mean):
        """Update sampler state."""
        # Update logic, likely using superclass methods if needed
        sampler_state = super().update_sampler_state(sampler_state)
        sampler_state['sde_step'] = sampler_state['sde_step'] + 1
        sampler_state['dmcmc_state'] = dmcmc_state
        sampler_state['last_mcmc_iterate'] = last_mcmc_iterate
        sampler_state['initizalized'] = True
        sampler_state['last_est_vals_mean'] = est_vals_mean
        return sampler_state

    def dmcmc_sampling_given_yt(self, rng_key, y, t, sigma, n_steps, model, model_param, x, dmcmc_state):
        model.get_value_and_grad = functools.partial(model.get_value_and_grad_sl, y=y, alpha=self.alpha, sigma=sigma, t=t)
        dmcmc_step_fn = functools.partial(self.dmcmc_sampler.step, model=model)        
        def scan_fn(carry, i):
            xs, x, state, rng_key = carry
            rng_key, subkey = jax.random.split(rng_key)
            temp_model_param = self.update_temperature(model_param, self.schedule, state['steps'] + 1)
            new_x, state, _ = dmcmc_step_fn(
                rng=subkey,
                x=x,
                model_param=temp_model_param,
                state=state,
                x_mask=temp_model_param.get('mask', None),
            )
            new_x = jnp.asarray(new_x, dtype=jnp.float32)
            xs = xs.at[i].set(new_x)
            return (xs, new_x, state, rng_key), None

        xs = jnp.zeros((n_steps, *x.shape), dtype=jnp.float32) 
        initial_carry = (xs, x, dmcmc_state, rng_key)
        (final_xs, final_x, final_dmcmc_state, final_rng_key), _ = jax.lax.scan(scan_fn, initial_carry, jnp.arange(n_steps))
        return final_xs, final_x, final_dmcmc_state

    def init_y(self, model, rng, x, model_param, state, x_mask=None):
        _ = x_mask  # Not used here by default
        x = jnp.asarray(x, dtype=jnp.float32)
        rng, sub_key_init_y, sub_key_ula = random.split(rng, 3)
        sigma = state['sigma']
        y = sigma * math.sqrt(self.epsilon) * jax.random.normal(sub_key_init_y, shape=x.shape)
        step_size = jnp.square(sigma) * self.epsilon / 2.
        
        def scan_fn(carry, key):
            y, x, dmcmc_state = carry
            
            rng_dmcmc, key_noise= random.split(key)
            # get the estimation of  E[X|Y_t0]
            xs, x, dmcmc_state = self.dmcmc_sampling_given_yt(rng_dmcmc, y, self.epsilon, sigma, self.config.sampler.mcmc_steps_in_ula, model, model_param, x, dmcmc_state)
            
            #TODO: compute mean
            est_vals_mean = xs[-self.init_y_est_mean_steps:].mean(axis=0)

            grad_y = (self.alpha.alpha(self.epsilon) * est_vals_mean - y) / (jnp.square(sigma) * self.epsilon)
            noise = jax.random.normal(key_noise, shape=x.shape)
            y_next = y + step_size * grad_y + jnp.sqrt(2. * step_size) * noise
            return (y_next, x, dmcmc_state), None

        keys = jax.random.split(sub_key_ula, self.config.sampler.init_y_ula_step)
        (y,x,dmcmc_state) , _ = jax.lax.scan(scan_fn, (y, jnp.zeros_like(x), state['dmcmc_state']), keys)
        
        # update state
        state['dmcmc_state'] = dmcmc_state
        state['last_mcmc_iterate'] = x
        return y, state

    def step(self, model, rng, x, model_param, state, x_mask=None):
        """Perform one step of SDE integration."""
        rng, subkey_dmcmc_sampling, subkey_sde_int = random.split(rng, 3) 

        _ = x_mask  # Not used here by default
        k = state['sde_step']
        sigma = state['sigma']

        y = jnp.asarray(x, dtype=jnp.float32)
        dmcmc_state = state['dmcmc_state']
        x0 = state['last_mcmc_iterate']
        
        # n_steps = self.mcmc_steps[k]

        # # sample from p(X|Yt) by discrete MCMC
        # model.get_value_and_grad = functools.partial(model.get_value_and_grad_sl, y=y, alpha=self.alpha, sigma=sigma, t=self.ts[k])
        # dmcmc_step_fn = functools.partial(self.dmcmc_sampler.step, model=model)


        # warmup_steps = n_steps - jnp.asarray(n_steps*self.config.sampler.mcmc_sample_ratio, dtype=jnp.int32)

        # def dmcmc_sampling(rng_key, x, state):
        #     carry = (jnp.zeros_like(x), x, state, rng_key)

        #     def dmcmc_step(i, carry):
        #         est_vals_mean, x, state, rng_key = carry
        #         rng_key, subkey = jax.random.split(rng_key)
        #         temp_model_param = self.update_temperature(model_param, self.schedule, state['steps'] + 1)
        #         new_x, state, _ = dmcmc_step_fn(
        #             rng=subkey,
        #             x=x,
        #             model_param=temp_model_param,
        #             state=state,
        #             x_mask=temp_model_param.get('mask', None),
        #         )
        #         new_x = jnp.asarray(new_x, dtype=jnp.float32)
        #         est_vals_mean = self.compute_mean(est_vals_mean, new_x, self.beta, i)
        #         return (est_vals_mean, new_x, state, rng_key)
            
        #     carry = jax.lax.fori_loop(0, warmup_steps, dmcmc_step, carry)
        #     est_vals_mean, new_x, state, rng_key = carry

        #     carry = (jnp.zeros_like(x), new_x, state, rng_key)
        #     carry = jax.lax.fori_loop(0, n_steps-warmup_steps, dmcmc_step, carry)
        #     est_vals_mean, new_x, state, rng_key = carry
        #     return est_vals_mean, new_x,  state

        # est_vals_mean, last_mcmc_iterate, dmcmc_state = dmcmc_sampling(subkey_dmcmc_sampling, x0, dmcmc_state)

        # sample from p(X|Yt) by discrete MCMC
        xs, last_mcmc_iterate, dmcmc_state = self.dmcmc_sampling_given_yt(subkey_dmcmc_sampling, y, self.ts[k], sigma, self.dmcmc_steps, model, model_param, x0, dmcmc_state)
        est_vals_mean = xs[-self.dmcmc_est_mean_steps:].mean(axis=0)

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
        new_state = self.update_sampler_state(state, dmcmc_state, last_mcmc_iterate, est_vals_mean)
        return y, new_state, est_vals_mean
        # return y, model.map_soln(y/self.alpha.alpha(self.ts[k + 1])), new_state, est_vals_mean

def build_sampler(config):
    return StochasticLocalization(config)