# Collection of alphas for generalized stochastic localization

# Libraries
import math
from tqdm import trange
import jax
import jax.numpy as jnp
from functools import partial
from typing import Optional, List, Callable
from .sde_integrators import *
from jax import lax


class Alpha:
    """Object defining the alpha(t) factor in generalized stochastic localization algorithm"""
    can_use_ei = False
    is_classic = False
    is_finite_time = False

    def g(self, t):
        raise NotImplementedError('g is not implemented yet.')

    def g_inv(self, t):
        raise NotImplementedError('g_inv is not implemented yet.')
    
    def alpha(self, t):
        return self.g(t) * jnp.sqrt(t)

    def alpha_dot(self, t):
        raise NotImplementedError('alpha_dot is not implemented yet.')

    def log_alpha_dot(self, t):
        raise NotImplementedError('log_alpha_dot is not implemented yet.')


class AlphaMnM(Alpha):
    """Implement alpha(t) = 1"""
    @partial(jax.jit, static_argnames=('self',))
    def g(self, t):
        return 1.0
    @partial(jax.jit, static_argnames=('self',))
    def alpha(self, t):
        return 1.0


class AlphaClassic(Alpha):
    """Implement alpha(t) = sqrt(t) * sqrt(t)"""
    can_use_ei = True
    is_classic = True
    
    # @partial(jax.jit, static_argnames=('self',))
    def g(self, t):
        return jnp.sqrt(t) 

    # @partial(jax.jit, static_argnames=('self',))
    def g_inv(self, t):
        return t ** 2

    # @partial(jax.jit, static_argnames=('self',))
    def alpha(self, t):
        return t
    
    # @partial(jax.jit, static_argnames=('self',))
    def alpha_dot(self, t):
        return 1.0

    # @partial(jax.jit, static_argnames=('self',))
    def log_alpha_dot(self, t):
        return 1. / t


class AlphaLogLinear(Alpha):
    """Implement alpha(t) = t^{a/2} * sqrt(t)"""
    can_use_ei = True

    def __init__(self, a=1.0):
        if a < 1.:
            raise ValueError('a has to be greater or equal than 1 (currently {:.2e}).'.format(a))
        self.a = a

    @jax.jit
    def g(self, t):
        return jnp.pow(t, self.a / 2.)
    
    @jax.jit
    def g_inv(self, t):
        return jnp.pow(t, 2. / self.a)
    
    @jax.jit
    def alpha(self, t):
        return jnp.pow(t, (self.a + 1.) / 2.)

    @jax.jit
    def alpha_dot(self, t):
        return (self.a + 1.) * jnp.pow(t, (self.a - 1.) / 2.) / 2.

    @jax.jit
    def log_alpha_dot(self, t):
        return (self.a + 1.) / (2. * t)


class AlphaGeometric(Alpha):
    """Implement alpha(t) = (t / T)^{a/2} * (1 - (t / T))^{-b/2} * sqrt(t)"""
    is_finite_time = True

    def __init__(self, T=1.0, a=1.0, b=1.0):
        if T <= 0.:
            raise ValueError('T has to be greater than 0 (currently {:.2e}).'.format(T))
        if a < 1.:
            raise ValueError('a has to be greater or equal than 1 (currently {:.2e}).'.format(a))
        if b <= 0.:
            raise ValueError('b has to be greater than 0 (currently {:.2e}).'.format(b))
        self.T = T
        self.a = a
        self.b = b
        self.a_equal_b = a == b
        self.is_case_11 = (a == 1.0) and (b == 1.0)
        self.is_case_21 = (a == 2.0) and (b == 1.0)
        self.is_case_105 = (a == 1.0) and (b == 0.5)
        self.is_case_12 = (a == 1.0) and (b == 2.0)
        self.can_use_ei = self.is_case_11 or self.is_case_21 or self.is_case_105 or self.is_case_12

    @jax.jit
    def g(self, t):
        t_over_T = t / self.T
        if self.is_case_11:
            return jnp.sqrt(t_over_T / (1. - t_over_T))
        else:
            return jnp.pow(t_over_T, self.a / 2.) * jnp.pow(1. - t_over_T, -self.b / 2.)

    @jax.jit
    def g_inv(self, t, n_attempts=512, precision=1e-10):
        if self.a_equal_b:
            t_pow_2_over_alpha = jnp.pow(t, 2. / self.a)
            return self.T * t_pow_2_over_alpha / (1. + t_pow_2_over_alpha)
        else:
            return self.binary_search(self.g, precision, self.T - precision, t, n_attempts)

    @jax.jit
    def alpha_dot(self, t):
        if self.is_case_11:
            return (1. / jnp.sqrt(self.T - t)) + ((t / jnp.pow(self.T - t, 3. / 2.)) / 2.)
        else:
            ret = (self.a + 1.) * jnp.pow(t, (self.a - 1.) / 2.) * jnp.pow(1. - (t / self.T), -self.b / 2.)
            ret += self.b * jnp.pow(t, (self.a + 1.) / 2.) * jnp.pow(self.T, self.b / 2.) / jnp.pow(self.T - t, (self.b / 2.) + 1.)
            return 0.5 * ret / jnp.pow(self.T, self.a / 2.)

    @jax.jit
    def log_alpha_dot(self, t):
        return ((self.a + 1.) / (2. * t)) + (self.b / (2. * (self.T - t)))

    @staticmethod
    @jax.jit
    def binary_search(f, low, high, target_value, n_attempts):
        def cond_fun(val):
            i, low, high, _ = val
            return i < n_attempts

        def body_fun(val):
            i, low, high, _ = val
            mid = (low + high) / 2.0
            f_mid = f(mid)
            new_low = jnp.where(f_mid < target_value, mid, low)
            new_high = jnp.where(f_mid >= target_value, mid, high)
            return i + 1, new_low, new_high, f_mid

        init_val = (0, low, high, 0.0)
        _, final_low, final_high, final_f_mid = lax.while_loop(cond_fun, body_fun, init_val)
        return (final_low + final_high) / 2.0


class AlphaLogTangent:
    """Implement alpha(t) = tan(0.5 * pi * t / T)^{alpha / 2} * sqrt(t)"""
    is_finite_time = True

    def __init__(self, T=1.0, a=1.0):
        if T <= 0.:
            raise ValueError('T has to be greater than 0 (currently {:.2e}).'.format(T))
        if a < 1.:
            raise ValueError('a has to be greater or equal than 1 (currently {:.2e}).'.format(a))
        self.T = T
        self.a = a

    @jax.jit
    def g(self, t):
        return jnp.pow(jnp.tan(0.5 * jnp.pi * t / self.T), self.a / 2.)

    @jax.jit
    def g_inv(self, t):
        return 2. * self.T * jnp.atan(jnp.pow(t, 2. / self.a)) / jnp.pi

    @jax.jit
    def alpha_dot(self, t):
        pi_t_over_2_T = 0.5 * jnp.pi * t / self.T
        ret = jnp.pow(jnp.tan(pi_t_over_2_T), self.a / 2.) / (2. * jnp.sqrt(t))
        ret += jnp.sqrt(t) * self.a * jnp.pi * (jnp.pow(jnp.sin(pi_t_over_2_T), (self.a / 2.) - 1.) /
                                                jnp.pow(jnp.cos(pi_t_over_2_T), (self.a / 2.) + 1.)) / (4. * self.T)
        return ret

    @jax.jit
    def log_alpha_dot(self, t):
        pi_t_over_2_T = 0.5 * jnp.pi * t / self.T
        ret = 1. / (2. * t)
        ret += (self.a * jnp.pi * (1. + (jnp.tan(pi_t_over_2_T)**2)) / jnp.tan(pi_t_over_2_T)) / (4. * self.T)
        return ret
    
    
def get_nabla_log_pt_from_mc_est(score_est, score_type, y, t, sigma, alpha, model_param):
    """Get \\nabla log p_t from any type of score estimator in JAX
    Args:
        score_est (function): Estimator of the score
        score_type (str): Type of score estimator
        y (jax.numpy.ndarray of shape (batch_size, *data_shape)): State to evaluate
        t (float): Current time
        sigma (jax.numpy.ndarray): Noise level
        alpha (alphas.Alpha): Alpha object
    Returns:
        nabla_log_p_t_y (jax.numpy.ndarray with the same shape as y): Value of the score at y
    """
    score_ = score_est(y, t, sigma, alpha, model_param)
    
    if score_type == 'nabla_log_p_t':
        return score_
    elif score_type == 'mc':
        return (alpha.alpha(t) * score_ - y) / (jnp.square(sigma) * t)
    elif score_type == 'mc_grad':
        return score_ / alpha.alpha(t)
    elif score_type == 'mc_reparam':
        return score_ / (sigma * jnp.sqrt(t))
    elif score_type == 'mc_grad_reparam':
        return score_ / alpha.alpha(t)
    else:
        raise NotImplementedError('Score type {} not implemented.'.format(score_type))


def make_time_discretization(T, K, eps_start=1e-6, eps_end=1e-6, split_in_middle=False, log_start=False, log_end=False):
    """Make a time discretization scheme using JAX
    Args:
        T (float): Maximum time
        K (int): Number of time discretization
        eps_start (float): Starting time (default is 1e-6)
        eps_end (float): Ending time offset (compared to T) (default is 1e-6)
        split_in_middle (bool): Whether to split the discretization at T/2 (default is False)
        log_start (bool): Whether to use logarithmic time near eps_start (default is False)
        log_end (bool): Whether to use logarithmic time near eps_end (default is False)
    Returns:
        ts (jax.Array of shape (K,)): Time discretization
    """
    # Check the values
    if eps_start > T - eps_end:
        raise ValueError(f'eps_start (={eps_start:.2e}) is greater than T - eps_end (= {T:.2e} - {eps_end:.2e} = {T-eps_end:.2e}).')

    # Auxiliary function
    def make_a_and_b(p):
        if log_start:
            a = jnp.logspace(math.log10(eps_start), math.log10(T / 2.), p)
        else:
            a = jnp.linspace(eps_start, T / 2., p)
        
        if log_end:
            b = jnp.flip(T - jnp.logspace(math.log10(eps_end), math.log10(T / 2.), p))
        else:
            b = jnp.flip(T - jnp.linspace(eps_end, T / 2., p))
        return a, b

    is_K_even = K % 2 == 0

    if not split_in_middle and log_start:
        return jnp.logspace(math.log10(eps_start), math.log10(T - eps_end), K)
    elif log_start or log_end:
        if is_K_even:
            a, b = make_a_and_b(K // 2)
            middle = jnp.linspace(a[-2], b[1], 2)
            return jnp.concatenate([a[:-1], middle, b[1:]])
        else:
            a, b = make_a_and_b((K // 2) + 1)
            middle = jnp.array([T / 2.])
            return jnp.concatenate([a[:-1], middle, b[1:]])
    else:
        return jnp.linspace(eps_start, T - eps_end, K)
    

def make_time_discretization_from_snr(log_g_sq, log_g_sq_inv, T, K, eps_start=1e-6, eps_end=1e-6):
    """Make a time discretization scheme from the SNR profile using JAX
    Args:
        g_sq (function): Function returning log g^2(t)
        g_sq_inv (function): Function returning the inverse of log g^2(t)
        T (float): Maximum time
        K (int): Number of time discretization
        eps_start (float): Starting time (default is 1e-6)
        eps_end (float): Ending time offset (compared to T) (default is 1e-6)
    Returns:
        ts (jax.Array of shape (K,)): Time discretization
    """
    # Check the values
    if eps_start > T - eps_end:
        raise ValueError(
            f'eps_start (={eps_start:.2e}) is greater than T - eps_end '
            f'(= {T:.2e} - {eps_end:.2e} = {T-eps_end:.2e}).'
        )

    # Evaluate the SNR
    snr_min, snr_max = log_g_sq(eps_start), log_g_sq(T - eps_end)
    
    # Segment the SNR
    snr_linspace = jnp.linspace(snr_min, snr_max, K)
    
    # Inverse the SNR using vmap
    return jax.vmap(log_g_sq_inv)(snr_linspace)
