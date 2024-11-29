import jax
import jax.numpy as jnp
from jax import random
import math
from functools import partial


@partial(jax.jit, static_argnames=('alpha'))
def integration_step_nabla_log_p_t(y_k, nabla_log_p_t, t_k_p_1, t_k, sigma, alpha, use_exponential_integrator, rng_key=0):
    """Do a single step of integration (either EM or EI) for a given SDE using JAX.
    Args:
        y_k (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_k
        nabla_log_p_t (function): Function corresponding to \nabla \log p_t(Y_t; \sigma))
        t_k_p_1 (float): Time t_{k+1}
        t_k (float): Time t_k
        sigma (float): Value of sigma
        alpha (Alpha object): Specific type of generalized stochastic localization factor
        use_exponential_integrator (bool): Whether to use the exponential integrator
        rng_key (jax.random.PRNGKey): Random key for generating random numbers
    Returns:
        y_k_p_1 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_{k+1}
    """
    delta = t_k_p_1 - t_k
    rng_key, subkey = random.split(rng_key)

    if use_exponential_integrator and alpha.can_use_ei:
        ratio = t_k_p_1 / t_k
        if alpha.is_classic:
            y_k_p_1 = ratio * y_k + (ratio - 1.) * jnp.square(sigma) * t_k * nabla_log_p_t(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt(ratio * delta) * random.normal(subkey, shape=y_k.shape)
        elif alpha.is_finite_time:
            t_k_over_T = t_k / alpha.T
            t_k_p_1_over_T = t_k_p_1 / alpha.T
            factor = ((1. - t_k_over_T) / (1. - t_k_p_1_over_T))**(alpha.b / 2.)
            ratio_pow_ap1_over_2 = ratio**((alpha.a + 1.) / 2.)
            y_k_p_1 = ratio_pow_ap1_over_2 * factor * y_k
            y_k_p_1 += (ratio_pow_ap1_over_2 * factor - 1.) * jnp.square(sigma) * t_k * nabla_log_p_t(y_k, t_k, sigma, alpha)

            if alpha.is_case_11:
                y_k_p_1 += sigma * jnp.sqrt((t_k_p_1_over_T / (1. - t_k_p_1_over_T)) *
                                             (-t_k_p_1 * jnp.log(ratio) + alpha.T * (ratio - 1.))) * random.normal(subkey, shape=y_k.shape)
            elif alpha.is_case_21:
                y_k_p_1 += (sigma * t_k_p_1 * jnp.sqrt((ratio - 1.) / (1. - t_k_p_1_over_T)) *
                            jnp.sqrt(0.5 * ((t_k_p_1 + t_k) / (t_k * t_k_p_1)) - (1. / alpha.T)) *
                            random.normal(subkey, shape=y_k.shape))
            elif alpha.is_case_105:
                factor_new = (jnp.arctanh(jnp.sqrt(1. - t_k_p_1_over_T)) -
                              jnp.arctanh(jnp.sqrt(1. - t_k_over_T))) / jnp.sqrt(alpha.T * (alpha.T - t_k_p_1))
                factor_new -= 1. / t_k_p_1
                factor_new += jnp.sqrt((alpha.T - t_k) / (alpha.T - t_k_p_1)) / t_k
                y_k_p_1 += sigma * t_k_p_1 * jnp.sqrt(factor_new) * random.normal(subkey, shape=y_k.shape)
            elif alpha.is_case_12:
                y_k_p_1 += (sigma * jnp.sqrt(delta * (t_k_p_1_over_T**2 + ratio) - 2. * t_k_p_1 *
                                              t_k_p_1_over_T * jnp.log(ratio)) * random.normal(subkey, shape=y_k.shape) /
                            (1. - t_k_p_1_over_T))
            else:
                raise ValueError('This alpha is not EI ready.')
        else:
            ratio_pow_ap1_over_2 = ratio**((alpha.a + 1.) / 2.)
            y_k_p_1 = ratio_pow_ap1_over_2 * y_k
            y_k_p_1 += (ratio_pow_ap1_over_2 - 1.) * jnp.square(sigma) * t_k * nabla_log_p_t(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt(t_k_p_1 * (ratio**alpha.a - 1.0) / alpha.a) * random.normal(subkey, shape=y_k.shape)
    else:
        log_alpha_dot_k = alpha.log_alpha_dot(t_k)
        y_k_p_1 = (1. + delta * log_alpha_dot_k) * y_k
        y_k_p_1 += delta * log_alpha_dot_k * jnp.square(sigma) * t_k * nabla_log_p_t(y_k, t_k, sigma, alpha)
        y_k_p_1 += sigma * jnp.sqrt(delta) * random.normal(subkey, shape=y_k.shape)
    return y_k_p_1


# @partial(jax.jit, static_argnames=('mc_est', 'alpha', 'use_exponential_integrator'))
def integration_step_mc_est(y_k, mc_est, t_k_p_1, t_k, sigma, alpha, model_param, use_exponential_integrator=None, rng_key=0):
    """Do a single step of integration (either EM or EI) for the given SDE using JAX.
    Args:
        y_k (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_k
        mc_est (function): Function corresponding to expectation over q_t(x|Y_t)
        t_k_p_1 (float): Time t_{k+1}
        t_k (float): Time t_k
        sigma (float): Value of sigma
        alpha (Alpha object): Specific type of generalized stochastic localization factor
        use_exponential_integrator (bool): Whether to use the exponential integrator (EM and EI are equivalent here)
        rng_key (jax.random.PRNGKey, optional): Random key for generating random numbers
    Returns:
        y_k_p_1 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_{k+1}
    """
    delta = t_k_p_1 - t_k
    rng_key, subkey = random.split(rng_key) if rng_key is not None else (None, None)

    if use_exponential_integrator:
        y_k_p_1 = y_k + (alpha.alpha(t_k_p_1) - alpha.alpha(t_k)) *  mc_est(y_k, t_k, sigma, alpha, model_param)
        y_k_p_1 += sigma * jnp.sqrt(delta) * random.normal(subkey, shape=y_k.shape)
    else:
        y_k_p_1 = y_k + delta * alpha.alpha_dot(t_k) * mc_est(y_k, t_k, sigma, alpha, model_param)
        y_k_p_1 += sigma * jnp.sqrt(delta) * random.normal(subkey, shape=y_k.shape)
    return y_k_p_1

@partial(jax.jit, static_argnames=('mc_est','alpha'))
def integration_step_mc_est_grad(y_k, mc_est, t_k_p_1, t_k, sigma, alpha, use_exponential_integrator, rng_key=0):
    """Do a single step of integration (either EM or EI) for the given SDE using JAX.
    
    Args:
        y_k (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_k.
        mc_est (function): Function corresponding to expected gradient \\mathbb{E}_{X \~ q_t(x|Y_t)}[\nabla log \\pi(X)].
        t_k_p_1 (float): Time t_{k+1}.
        t_k (float): Time t_k.
        sigma (float): Value of sigma.
        alpha (Alpha object): Specifies the localization factor.
        use_exponential_integrator (bool): Whether to use the exponential integrator.
        rng_key (jax.random.PRNGKey): Random key for generating random numbers.
    
    Returns:
        y_k_p_1 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_{k+1}.
    """
    delta = t_k_p_1 - t_k
    rng_key, subkey = random.split(rng_key)

    if use_exponential_integrator and alpha.can_use_ei:
        ratio = t_k_p_1 / t_k
        if alpha.is_classic:
            y_k_p_1 = ratio * y_k + (ratio - 1.) * jnp.square(sigma) * mc_est(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt(ratio * delta) * random.normal(subkey, shape=y_k.shape)
        elif alpha.is_finite_time:
            t_k_over_T = t_k / alpha.T
            t_k_p_1_over_T = t_k_p_1 / alpha.T
            factor = jnp.sqrt((1. - t_k_over_T) / (1. - t_k_p_1_over_T))
            y_k_p_1 = ratio * factor * y_k + (ratio * factor - 1.) * jnp.square(sigma) * \
                      t_k * mc_est(y_k, t_k, sigma, alpha) / alpha.alpha(t_k)
            y_k_p_1 += sigma * jnp.sqrt((t_k_p_1_over_T / (1. - t_k_p_1_over_T)) *
                                       (-t_k_p_1 * jnp.log(ratio) + alpha.T * (ratio - 1.))) * random.normal(subkey, shape=y_k.shape)
        else:
            ratio_pow_ap1_over_2 = jnp.power(ratio, (alpha.a + 1.) / 2.)
            y_k_p_1 = ratio_pow_ap1_over_2 * y_k
            y_k_p_1 += (ratio_pow_ap1_over_2 - 1.) * jnp.square(sigma) * \
                       mc_est(y_k, t_k, sigma, alpha) / jnp.power(t_k, (alpha.a - 1.) / 2.)
            y_k_p_1 += sigma * jnp.sqrt(t_k_p_1 * (jnp.power(ratio, alpha.a) - 1.0) / alpha.a) * random.normal(subkey, shape=y_k.shape)
    else:
        log_alpha_dot_k = alpha.log_alpha_dot(t_k)
        y_k_p_1 = (1. + log_alpha_dot_k * delta) * y_k
        y_k_p_1 += delta * log_alpha_dot_k * \
                   jnp.square(sigma) * t_k * mc_est(y_k, t_k, sigma, alpha) / alpha.alpha(t_k)
        y_k_p_1 += sigma * jnp.sqrt(delta) * random.normal(subkey, shape=y_k.shape)

    return y_k_p_1


@partial(jax.jit, static_argnames=('mc_est','alpha'))
def integration_step_mc_est_reparam(y_k, mc_est, t_k_p_1, t_k, sigma, alpha, use_exponential_integrator, rng_key=0):
    """Do a single step of integration (either EM or EI) for the given SDE using JAX.
    
    Args:
        y_k (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_k
        mc_est (function): Function corresponding to \\mathbb{E}_{Z \~ q(z | Y_t)}[Z]
        t_k_p_1 (float): Time t_{k+1}
        t_k (float): Time t_k
        sigma (float): Value of sigma
        alpha (Alpha object): Specific type of generalized stochastic localization factor
        use_exponential_integrator (bool): Whether to use the exponential integrator
        rng_key (jax.random.PRNGKey): Random key for generating random numbers
    
    Returns:
        y_k_p_1 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_{k+1}
    """
    delta = t_k_p_1 - t_k
    rng_key, subkey = random.split(rng_key)

    if use_exponential_integrator and alpha.can_use_ei:
        ratio = t_k_p_1 / t_k
        if alpha.is_classic:
            y_k_p_1 = ratio * y_k + (ratio - 1.) * sigma * jnp.sqrt(t_k) * mc_est(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt(ratio * delta) * random.normal(subkey, shape=y_k.shape)
        elif alpha.is_finite_time:
            t_k_over_T = t_k / alpha.T
            t_k_p_1_over_T = t_k_p_1 / alpha.T
            factor = jnp.sqrt((1. - t_k_over_T) / (1. - t_k_p_1_over_T))
            y_k_p_1 = ratio * factor * y_k + (ratio * factor - 1.) * sigma * \
                      jnp.sqrt(t_k) * mc_est(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt((t_k_p_1_over_T / (1. - t_k_p_1_over_T)) *
                                        (-t_k_p_1 * jnp.log(ratio) + alpha.T * (ratio - 1.))) * random.normal(subkey, shape=y_k.shape)
        else:
            ratio_pow_ap1_over_2 = jnp.power(ratio, (alpha.a + 1.) / 2.)
            y_k_p_1 = ratio_pow_ap1_over_2 * y_k
            y_k_p_1 += (ratio_pow_ap1_over_2 - 1.) * sigma * jnp.sqrt(t_k) * mc_est(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt(t_k_p_1 * (jnp.power(ratio, alpha.a) - 1.0) / alpha.a) * random.normal(subkey, shape=y_k.shape)
    else:
        log_alpha_dot_k = alpha.log_alpha_dot(t_k)
        y_k_p_1 = (1. + log_alpha_dot_k * delta) * y_k
        y_k_p_1 += delta * log_alpha_dot_k * sigma * jnp.sqrt(t_k) * mc_est(y_k, t_k, sigma, alpha)
        y_k_p_1 += sigma * jnp.sqrt(delta) * random.normal(subkey, shape=y_k.shape)

    return y_k_p_1

@partial(jax.jit, static_argnames=('mc_est','alpha'))
def integration_step_mc_est_grad_reparam(y_k, mc_est, t_k_p_1, t_k, sigma, alpha, use_exponential_integrator, rng_key=0):
    """Do a single step of integration (either EM or EI) for the given SDE using JAX.
    
    Args:
        y_k (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_k
        mc_est (function): Function corresponding to \\mathbb{E}_{Z \~ q(z | Y_t)}[\nabla \\log \\pi((Y_t / alpha(t)) + (sigma/g(t)) * Z)]
        t_k_p_1 (float): Time t_{k+1}
        t_k (float): Time t_k
        sigma (float): Value of sigma
        alpha (Alpha object): Specific type of generalized stochastic localization factor
        use_exponential_integrator (bool): Whether to use the exponential integrator
        rng_key (jax.random.PRNGKey): Random key for generating random numbers
    
    Returns:
        y_k_p_1 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Sample from step t_{k+1}
    """
    delta = t_k_p_1 - t_k
    rng_key, subkey = random.split(rng_key)

    if use_exponential_integrator and alpha.can_use_ei:
        ratio = t_k_p_1 / t_k
        if alpha.is_classic:
            y_k_p_1 = ratio * y_k + (ratio - 1.) * jnp.square(sigma) * mc_est(y_k, t_k, sigma, alpha)
            y_k_p_1 += sigma * jnp.sqrt(ratio * delta) * random.normal(subkey, shape=y_k.shape)
        elif alpha.is_finite_time:
            t_k_over_T = t_k / alpha.T
            t_k_p_1_over_T = t_k_p_1 / alpha.T
            factor = jnp.sqrt((1. - t_k_over_T) / (1. - t_k_p_1_over_T))
            y_k_p_1 = ratio * factor * y_k + (ratio * factor - 1.) * jnp.square(sigma) * \
                      t_k * mc_est(y_k, t_k, sigma, alpha) / alpha.alpha(t_k)
            y_k_p_1 += sigma * jnp.sqrt((t_k_p_1_over_T / (1. - t_k_p_1_over_T)) *
                                        (-t_k_p_1 * jnp.log(ratio) + alpha.T * (ratio - 1.))) * random.normal(subkey, shape=y_k.shape)
        else:
            ratio_pow_ap1_over_2 = jnp.power(ratio, (alpha.a + 1.) / 2.)
            y_k_p_1 = ratio_pow_ap1_over_2 * y_k
            y_k_p_1 += (ratio_pow_ap1_over_2 - 1.) * jnp.square(sigma) * \
                       mc_est(y_k, t_k, sigma, alpha) / jnp.power(t_k, (alpha.a - 1.) / 2.)
            y_k_p_1 += sigma * jnp.sqrt(t_k_p_1 * (jnp.power(ratio, alpha.a) - 1.0) / alpha.a) * random.normal(subkey, shape=y_k.shape)
    else:
        log_alpha_dot_k = alpha.log_alpha_dot(t_k)
        y_k_p_1 = (1. + log_alpha_dot_k * delta) * y_k
        y_k_p_1 += delta * log_alpha_dot_k * \
                   jnp.square(sigma) * t_k * mc_est(y_k, t_k, sigma, alpha) / alpha.alpha(t_k)
        y_k_p_1 += sigma * jnp.sqrt(delta) * random.normal(subkey, shape=y_k.shape)

    return y_k_p_1