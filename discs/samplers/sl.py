"""Stochastic Localization Sampler Class."""

from discs.samplers import abstractsampler
import jax
from jax import random, lax
import jax.numpy as jnp
from discs.common.sl_utils import *
from typing import NamedTuple
import numpy as np

class MCMCScoreEstimator_Params(NamedTuple):
    step_size: float
    n_mcmc_samples: int
    n_mcmc_chains: int
    keep_mcmc_length: int
    target_acceptance: float = 0.75
    init_mcmc_factor: int = 50

def sample_multivariate_normal_diag(rng_key, batch_size, mean, variance):
    """Sample according to multivariate normal with diagonal covariance matrix using JAX"""
    z = jax.random.normal(rng_key, mean.shape)  # Generate random normal samples
    return jnp.sqrt(variance) * z + mean


def log_prob_multivariate_normal_diag(samples, mean, variance, sum_indexes):
    """Evaluate the log density of multivariate normal with diagonal covariance matrix using JAX

    WARNING: Single sample along a batch size
    
    The multiplicative factor
            - 0.5 * dim * jnp.log(2.0 * jnp.pi * variance)
    was removed.
    """
    ret = -0.5 * jnp.sum(jnp.square(samples - mean), axis=sum_indexes,keepdims=True)
    ret /= variance
    return ret.squeeze()


def heuristics_step_size_vectorized(stepsize, mean_acceptance, target_acceptance=0.75, factor=1.03, tol=0.01):
    """Heuristic for adaptive step size in a vectorized fashion using JAX"""

    expand_dims = (stepsize.shape[0], *(1,) * (len(stepsize.shape) - 1))
    condition1 = (mean_acceptance - target_acceptance > tol).reshape(expand_dims)
    condition2 = (target_acceptance - mean_acceptance > tol).reshape(expand_dims)
    
    # Apply condition for increase in step size
    stepsize = jnp.minimum(
        jnp.where(condition1, stepsize * factor, stepsize),
        jnp.ones_like(stepsize)
    )
    
    # Apply condition for decrease in step size
    stepsize = jnp.minimum(
        jnp.where(condition2, stepsize / factor, stepsize),
        jnp.ones_like(stepsize)
    )

    return stepsize


class StochasticLocalization(abstractsampler.AbstractSampler):
    """Stochastic Localization Sampler Class."""
    def __init__(self, config):
        self.config = config
        self.sample_shape = config.model.shape
        self.num_categories = config.model.num_categories
        
        # Initialize SL parameters
        # self.sigma = 1e-2 #np.prod(config.model.shape)/np.sqrt(np.prod(config.model.shape)) #jnp.sqrt(jnp.array((config.sampler.R / jnp.sqrt(np.prod(config.model.shape)))**2 + config.sampler.tau**2))  # Assuming sigma is specified in the config
        
        self.MCMC_Params = MCMCScoreEstimator_Params(
            step_size=config.sampler.mcmc_step_size,
            n_mcmc_samples=config.sampler.n_mcmc_steps,
            n_mcmc_chains=config.sampler.n_mcmc_chains,
            keep_mcmc_length=int(0.5 * config.sampler.n_mcmc_steps),
            target_acceptance=config.sampler.target_acceptance,
            init_mcmc_factor=config.sampler.init_mcmc_factor
        )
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
        state['step_size'] = self.MCMC_Params.step_size * jnp.ones(((self.MCMC_Params.n_mcmc_chains*self.config.experiment.batch_size, *(1,) * len(self.sample_shape))))
        state['last_mcmc_iterate'] = jnp.zeros((self.MCMC_Params.n_mcmc_chains*self.config.experiment.batch_size, *self.sample_shape))
        state['initizalized'] = False
        state['sigma'] = .999 * jnp.ones(shape=(), dtype=jnp.float32)
        state['n_steps_ratio'] = 1
        return state

    def update_sampler_state(self, sampler_state, step_size, last_mcmc_iterate, sigma):
        """Update sampler state."""
        # Update logic, likely using superclass methods if needed
        sampler_state = super().update_sampler_state(sampler_state)
        sampler_state['sde_step'] = sampler_state['sde_step'] + 1
        sampler_state['step_size'] = step_size
        sampler_state['last_mcmc_iterate'] = last_mcmc_iterate
        sampler_state['initizalized'] = True
        sampler_state['sigma'] = sigma
        # sampler_state['n_steps_ratio'] = max([sampler_state['n_steps_ratio']*.9, 1e-2])
        return sampler_state

    def step(self, model, rng, x, model_param, state, x_mask=None):
        """Perform one step of SDE integration."""
        _ = x_mask  # Not used here by default
        k = state['sde_step']
        sigma = state['sigma']

        # Initialize y: if k == 0, need special initialization, else copy x
        def init_y_spec(_):
            y = jnp.zeros_like(x,dtype=jnp.float32) #self.alpha.alpha(self.ts[k])/2 * jnp.ones_like(x)
            return y
        def init_y_copy(_):
            return jnp.asarray(x, dtype=jnp.float32)
        y = lax.cond(jnp.logical_not(state['initizalized']), init_y_spec, init_y_copy, None)

        
        # Calculate score using the provided estimator
        # def nabla_log_p_t(y, t, sigma, alpha):
        #     return get_nabla_log_pt_from_mc_est(
        #         self.score_est, 
        #         self.config.sampler.score_type, 
        #         y, t, sigma, alpha, model_param
        #     )
        
        # rng, subkey_init_sampling, subkey_normal_sampling, subkey_sde_int = random.split(rng, 4)        
        rng, subkey_normal_sampling, subkey_sde_int = random.split(rng, 3)        

        # Get MCMC estimation
        orig_shape = y.shape
        tiled_y = jnp.tile(y, (self.MCMC_Params.n_mcmc_chains, *(1,) * (len(y.shape)))).reshape((self.MCMC_Params.n_mcmc_chains*orig_shape[0], *orig_shape[1:])) # shape (n_mcmc_chains*batch_size, *data_shape)
        
        step_size = state['step_size']
        z0 = state['last_mcmc_iterate']


        log_prob_and_grad = lambda z: model.get_value_and_grad_at_t(model_param, z, tiled_y, self.alpha, sigma, self.ts[k])
        sum_indexes = tuple([i+1 for i in range(len(z0.shape)-1)])

        # def mala_mcmc_init(z, step_size, rng_key):
        #     """Perform multiple steps of the MALA algorithm

        #         X_{k+1} = X_k + steps_size * score(X_k) + sqrt(2 * step_size) * Z_k

        #     Args:
        #         x0 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Initial sample
        #         step_size (float): Step size for Langevin
        #         return_intermediates_gradients (bool): Whether to return intermediates gradients
        #             (only if return_intermediates is True)

        #     Returns:
        #         x (jax.numpy.ndarray of shape (batch_size, *data_shape)): Final sample of the Langevin chain
        #     """
        #     log_prob_z, grad_z = log_prob_and_grad(z)
        #     n_steps = self.MCMC_Params.n_mcmc_samples * self.MCMC_Params.init_mcmc_factor
        #     z_s = jnp.zeros((n_steps, *z.shape))

        #     expand_dims = (z.shape[0], *(1,) * (len(z.shape) - 1))

        #     def mala_step(carry, i):
        #         z, log_prob_z, grad_z, step_size, z_s, rng_key = carry

        #         rng_key, subkey = jax.random.split(rng_key)

        #         z_prop = sample_multivariate_normal_diag(
        #             subkey,
        #             batch_size=z.shape[0],
        #             mean=z + step_size * grad_z,
        #             variance=2.0 * step_size
        #         )

        #         log_prob_z_prop, grad_z_prop = log_prob_and_grad(z_prop)

        #         joint_prop = log_prob_z_prop - log_prob_multivariate_normal_diag(
        #             z_prop,
        #             mean=z + step_size * grad_z,
        #             variance=2.0 * step_size,
        #             sum_indexes=sum_indexes
        #         )
        #         joint_orig = log_prob_z - log_prob_multivariate_normal_diag(
        #             z,
        #             mean=z_prop + step_size * grad_z_prop,
        #             variance=2.0 * step_size,
        #             sum_indexes=sum_indexes
        #         )

        #         log_acc = joint_prop - joint_orig
        #         mask = jnp.log(jax.random.uniform(subkey, log_prob_z_prop.shape)) < log_acc
        #         expand_mask = mask.reshape(expand_dims)
        #         z = jnp.where(expand_mask, z_prop, z)
        #         log_prob_z = jnp.where(mask, log_prob_z_prop, log_prob_z)
        #         grad_z = jnp.where(expand_mask, grad_z_prop, grad_z)
        #         step_size = heuristics_step_size_vectorized(step_size,
        #             jnp.minimum(jnp.ones_like(log_acc), jnp.exp(log_acc)),
        #             target_acceptance=self.MCMC_Params.target_acceptance)
        #         z_s = z_s.at[i].set(z)
        #         return (z, log_prob_z, grad_z, step_size, z_s, rng_key), None

        #     carry = (z, log_prob_z, grad_z, step_size, z_s, rng_key)

        #     carry, _ = jax.lax.scan(mala_step, carry, jnp.arange(n_steps))
            
        #     z, log_prob_z, grad_z, step_size, z_s, rng_key = carry
        #     return z_s, step_size

        def mala_mcmc(z, step_size, rng_key):
            """Perform multiple steps of the MALA algorithm

                X_{k+1} = X_k + steps_size * score(X_k) + sqrt(2 * step_size) * Z_k

            Args:
                x0 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Initial sample
                step_size (float): Step size for Langevin
                return_intermediates_gradients (bool): Whether to return intermediates gradients
                    (only if return_intermediates is True)

            Returns:
                x (jax.numpy.ndarray of shape (batch_size, *data_shape)): Final sample of the Langevin chain
            """
            log_prob_z, grad_z = log_prob_and_grad(z)
            n_steps = self.MCMC_Params.n_mcmc_samples #* state['n_steps_ratio']
            z_s = jnp.zeros((n_steps, *z.shape))

            expand_dims = (z.shape[0], *(1,) * (len(z.shape) - 1))

            def mala_step(carry, i):
                z, log_prob_z, grad_z, step_size, z_s, rng_key = carry

                rng_key, subkey = jax.random.split(rng_key)

                z_prop = sample_multivariate_normal_diag(
                    subkey,
                    batch_size=self.MCMC_Params.n_mcmc_chains*self.config.experiment.batch_size,
                    mean=z + step_size * grad_z,
                    variance=step_size
                )

                log_prob_z_prop, grad_z_prop = log_prob_and_grad(z_prop)

                joint_prop = log_prob_z_prop - log_prob_multivariate_normal_diag(
                    z_prop,
                    mean=z + step_size * grad_z,
                    variance= step_size,
                    sum_indexes=sum_indexes
                )
                joint_orig = log_prob_z - log_prob_multivariate_normal_diag(
                    z,
                    mean=z_prop + step_size * grad_z_prop,
                    variance= step_size,
                    sum_indexes=sum_indexes
                )
                # Compute log-densities at the proposal
                log_acc = joint_prop - joint_orig
                mask = jnp.log(jax.random.uniform(subkey, log_prob_z_prop.shape)) < log_acc
                expand_mask = mask.reshape(expand_dims)
                # jax.debug.breakpoint()
                z = jnp.where(expand_mask, z_prop, z)
                log_prob_z = jnp.where(mask, log_prob_z_prop, log_prob_z)
                grad_z = jnp.where(expand_mask, grad_z_prop, grad_z)
                step_size = heuristics_step_size_vectorized(step_size,
                    jnp.minimum(jnp.ones_like(log_acc), jnp.exp(log_acc)),
                    target_acceptance=self.MCMC_Params.target_acceptance)
                z_s = z_s.at[i].set(z)
                return (z, log_prob_z, grad_z, step_size, z_s, rng_key), None

            carry = (z, log_prob_z, grad_z, step_size, z_s, rng_key)

            carry, _ = jax.lax.scan(mala_step, carry, jnp.arange(n_steps))
            
            z, log_prob_z, grad_z, step_size, z_s, rng_key = carry
            return z_s, step_size

        
        # def sample_init(z, step_size, rng):
        #     rng, subkey = random.split(rng)
        #     z_s, new_step_size = mala_mcmc_init(
        #     z,
        #     step_size,
        #     subkey,
        #     )
        #     return z_s, new_step_size

        def sample(z, step_size, rng):
            rng, subkey = random.split(rng)
            z_s, new_step_size = mala_mcmc(
            z,
            step_size,
            subkey,
            )
            return z_s, new_step_size
        

        # def true_fun_init_sampling(carry):
        #     z0, step_size, subkey_init_sampling= carry
        #     res = sample_init(z0, step_size, subkey_init_sampling)
        #     return res[0][-1], res[1]

        # def false_fun_init_sampling(carry):
        #     z0, _, _ = carry
        #     return z0, step_size
        
        # carry = (z0, step_size, subkey_init_sampling)

        # z0, step_size = lax.cond(
        #     jnp.logical_not(state['initizalized']),
        #     true_fun_init_sampling,
        #     false_fun_init_sampling,
        #     carry
        # )
        zs, new_step_size = sample(z0, step_size, subkey_normal_sampling)
        zs = zs[-self.MCMC_Params.keep_mcmc_length:]
        last_mcmc_iterate = zs[-1]
        # zs = zs.mean(axis=0)
        # jax.debug.breakpoint()
        est_vals = model.est_func(model_param, zs, tiled_y, self.alpha, sigma, self.ts[k])
        est_vals_mean = est_vals.reshape((-1, *orig_shape)).mean(axis=0)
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
        new_state = self.update_sampler_state(state, new_step_size, last_mcmc_iterate, sigma)
        # soln = model.map_soln(y/self.alpha.alpha(self.ts[k+1]))
        # obj = model.forward(model_param, soln)
        # jax.debug.breakpoint()
        # diff = (model.map_soln(y/self.alpha.alpha(self.ts[k+1])) - model.map_soln(est_vals_mean)).mean(-1)
        # self.alpha.alpha(self.ts[k]) / sigma ** 2 / self.ts[k] * y
        # jax.debug.breakpoint()
        judge_logconcave = model.judge_logconcave(model_param, zs.mean(0), y, self.alpha, sigma, self.ts[k+1])
        # jax.debug.print("sde step: {}", state['sde_step'])
        # jax.debug.print("judge_logconcave: {}", judge_logconcave)

        return y, model.map_soln(est_vals_mean), new_state, est_vals_mean
        # return y, model.map_soln(y/self.alpha.alpha(self.ts[k + 1])), new_state, est_vals_mean

        # return y, soln, new_state, None

    
        final_index = len(self.ts) - 1  # Index of the final time step

        # Define the function for the "if" branch (k == final_index)
        def if_final_step(_):
            # ret = y #+ jnp.square(self.sigma) * self.ts[-1] * nabla_log_p_t(y, self.ts[-1], self.sigma, self.alpha)
            return est_vals_mean, new_state, None

        # Define the function for the "else" branch (k != final_index)
        def else_not_final_step(_):
            return y, new_state, None

        # Use lax.cond for the conditional logic without causing Tracer errors
        return lax.cond(k == final_index, if_final_step, else_not_final_step, None)
    

def build_sampler(config):
    return StochasticLocalization(config)