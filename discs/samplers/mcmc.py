# Markov Chain Monte Carlo algorithms

# Libraries
from jax import lax
import jax
import jax.numpy as jnp
from functools import partial


def heuristics_step_size(stepsize, mean_acceptance, target_acceptance=0.75, factor=1.03, tol=0.01):
    """Heuristic for adaptive step size"""
    stepsize = jnp.where(mean_acceptance - target_acceptance > tol, stepsize * factor, stepsize)
    stepsize = jnp.where(target_acceptance - mean_acceptance > tol, stepsize / factor, stepsize)
    return jnp.minimum(stepsize, 1.0)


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
    
# @partial(jax.jit, static_argnames=('score','n_steps', 'return_intermediates', 'return_intermediates_gradients'))
# @jax.jit
def ula_mcmc(x0, step_size, score, n_steps, rng_key, return_intermediates=False, return_intermediates_gradients=False):
    """Perform multiple steps of the ULA algorithm

        X_{k+1} = X_k + steps_size * score(X_k) + sqrt(2 * step_size) * Z_k

    Args:
        x0 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Initial sample
        step_size (float): Step size for Langevin
        score (function): Gradient of the log-likelihood of the target distribution
        n_steps (int): Number of steps of the algorithm
        rng_key (jax.random.PRNGKey): Random key for generating noise
        return_intermediates (bool): Whether to return intermediates states
        return_intermediates_gradients (bool): Whether to return intermediates gradients
            (only if return_intermediates is True)

    Returns:
        x (jax.numpy.ndarray of shape (batch_size, *data_shape)): Final sample of the Langevin chain
    """
    
    def ula_step(carry, i):
        x, rng_key = carry
        rng_key, subkey = jax.random.split(rng_key)
        grad_x = score(x)  # Get the gradient of the log-likelihood
        noise = jax.random.normal(subkey, x.shape)  # Sample noise for Langevin dynamics
        x = x + step_size * grad_x + jnp.sqrt(2.0 * step_size) * noise  # Langevin update
        return (x, rng_key), (x, grad_x)

    # Initialize state
    x = x0
    rng_key, subkey = jax.random.split(rng_key)

    # Perform ULA steps
    (x, _), (xs, grad_xs) = lax.scan(ula_step, (x, subkey), jnp.arange(n_steps))

    # Return results using lax.cond
    def return_intermediates_fn(_):
        return lax.cond(return_intermediates_gradients, lambda _: (xs, grad_xs), lambda _: xs, operand=None)

    return lax.cond(return_intermediates, return_intermediates_fn, lambda _: x, operand=None)
    

# @partial(jax.jit, static_argnames=('log_prob_and_grad', 'n_steps', 'return_intermediates', 'return_intermediates_gradients'))
# @jax.jit
def mala_mcmc(
        x0,
        step_size,
        log_prob_and_grad,
        n_steps,
        rng_key,
        per_chain_step_size=True,
        return_intermediates=False,
        return_intermediates_gradients=False,
        target_acceptance=0.75):
    """Perform multiple steps of the MALA algorithm

        X_{k+1} = X_k + steps_size * score(X_k) + sqrt(2 * step_size) * Z_k

    Args:
        x0 (jax.numpy.ndarray of shape (batch_size, *data_shape)): Initial sample
        step_size (float): Step size for Langevin
        log_prob_and_grad (function): Function that returns the log-probability and its gradient
        n_steps (int): Number of steps of the algorithm
        per_chain_step_size (bool): Use a per chain step size (default is True)
        return_intermediates (bool): Whether to return intermediates steps
        target_acceptance (float): Default is 0.75
        return_intermediates_gradients (bool): Whether to return intermediates gradients
            (only if return_intermediates is True)

    Returns:
        x (jax.numpy.ndarray of shape (batch_size, *data_shape)): Final sample of the Langevin chain
    """
    sum_indexes = tuple([i+1 for i in range(len(x0.shape)-1)])  # TODO: warning, this is a hack
    x = x0
    log_prob_x, grad_x = log_prob_and_grad(x)
    
    if return_intermediates:
        xs = jnp.empty((n_steps, *x.shape))
        if return_intermediates_gradients:
            grad_xs = jnp.empty_like(xs)

    # Reshape the step size if it hasn't been done yet
    if per_chain_step_size and not (isinstance(step_size, jnp.ndarray) and len(step_size.shape) > 0):
        step_size = step_size * jnp.ones((x.shape[0], *(1,) * (len(x.shape) - 1)))

    expand_dims = (x.shape[0], *(1,) * (len(x.shape) - 1))

    def mala_step(carry, i):
        x, log_prob_x, grad_x, step_size, rng_key = carry
        rng_key, subkey = jax.random.split(rng_key)
        
        # Sample the proposal
        x_prop = sample_multivariate_normal_diag(
            subkey,
            batch_size=x.shape[0],
            mean=x + step_size * grad_x,
            variance=2.0 * step_size
        )
        # Compute log-densities at the proposal
        log_prob_x_prop, grad_x_prop = log_prob_and_grad(x_prop)
        
        # Compute the MH ratio
        joint_prop = log_prob_x_prop - \
            log_prob_multivariate_normal_diag(
                x_prop,
                mean=x + step_size * grad_x,
                variance=2.0 * step_size,
                sum_indexes=sum_indexes)
        joint_orig = log_prob_x - log_prob_multivariate_normal_diag(
            x,
            mean=x_prop + step_size * grad_x_prop,
            variance=2.0 * step_size,
            sum_indexes=sum_indexes)
        
        # Acceptance step
        log_acc = joint_prop - joint_orig
        mask = jnp.log(jax.random.uniform(subkey, log_prob_x_prop.shape)) < log_acc

        expand_mask = mask.reshape(expand_dims)
        x = jnp.where(expand_mask, x_prop, x)
        log_prob_x = jnp.where(mask, log_prob_x_prop, log_prob_x)
        grad_x = jnp.where(expand_mask, grad_x_prop, grad_x)
        
        # Update the step size
        step_size = lax.cond(
            per_chain_step_size,
            lambda _: heuristics_step_size_vectorized(step_size,
                                                      jnp.minimum(jnp.ones_like(log_acc), jnp.exp(log_acc)),
                                                      target_acceptance=target_acceptance),
            lambda _: heuristics_step_size(step_size,
                                           jnp.minimum(jnp.ones_like(log_acc), jnp.exp(log_acc)).mean(),
                                           target_acceptance=target_acceptance),
            operand=None
        )
        
        return (x, log_prob_x, grad_x, step_size, rng_key), (x, grad_x)

    # Initialize state
    rng_key, subkey = jax.random.split(rng_key)
    carry = (x, log_prob_x, grad_x, step_size, subkey)
    
    # Perform MALA steps
    (x, log_prob_x, grad_x, step_size, _), (xs, grad_xs) = lax.scan(mala_step, carry, jnp.arange(n_steps))
    
    # Return results using lax.cond
    if return_intermediates:
        if return_intermediates_gradients:
            return xs, grad_xs, step_size
        else:
            return xs, step_size
    else:
        return x, step_size


# @partial(jax.jit, static_argnames=('score'))
@jax.jit
def underdamped_langevin_mcmc(x0, step_size, friction, lipschitz_cte, score, n_steps, rng_key, return_intermediates=False):
    """Perform multiple steps of the Underdamped Langevin algorithm by Sachs et al. (2017) using JAX

    Args:
        x0 (jnp.ndarray of shape (batch_size, *data_shape)): Initial sample
        step_size (float): Step size for Langevin
        friction (float): Friction coefficient
        lipschitz_cte (float): Lipschitz constant
        score (function): Gradient of the log-likelihood of the target distribution
        n_steps (int): Number of steps of the algorithm
        rng_key (jax.random.PRNGKey): Random key for generating noise
        return_intermediates (bool): Whether to return intermediates steps

    Returns:
        x (jnp.ndarray of shape (batch_size, *data_shape)): Final sample of the Langevin chain
    """
    
    # Useful constants
    u = 1. / lipschitz_cte
    zeta1 = jnp.exp(-friction)
    zeta2 = jnp.exp(-2 * friction)
    
    # Initial values
    v = jnp.zeros_like(x0)
    x = x0
    
    def mcmc_step(carry, i):
        x, v, rng_key = carry
        rng_key, subkey = jax.random.split(rng_key)
        
        x = x + step_size * v / 2  # x_{t+1}
        psi = score(x)
        v = v + u * step_size * psi / 2  # v_{t+1}
        v = zeta1 * v + u * step_size * psi / 2 + jnp.sqrt(u * (1 - zeta2)) * jax.random.normal(subkey, x.shape)  # v_{t+1}
        x = x + step_size * v / 2  # y_{t+1}
        
        return (x, v, rng_key), x

    # Perform MCMC steps
    carry = (x, v, rng_key)
    carry, xs = lax.scan(mcmc_step, carry, jnp.arange(n_steps))
    x, v, rng_key = carry

    # Return results using lax.cond
    return lax.cond(return_intermediates, lambda _: xs, lambda _: x, operand=None)


def batch_matrix_vector_product(z, A):
    A_inv = jax.vmap(jnp.linalg.inv)(A)
    zT_Ainv = jax.vmap(lambda z, A_inv: jnp.dot(z, A_inv))(z, A_inv)
    result = jax.vmap(lambda zT_Ainv, z: jnp.dot(zT_Ainv, z))(zT_Ainv, z)
    return result


def get_log_prob_and_grad(z, y, t, sigma, alpha, model_param):
    bs = y.shape[0]
    flatten_z = z.reshape(bs, -1)
    flatten_y = y.reshape(bs, -1)
    cov = 2*alpha.alpha(t)**2/(sigma**2*t) * jax.vmap(jnp.diag)(flatten_y/alpha.alpha(t) - .5)
    def fun(z, A):
        log_prob = -.5* batch_matrix_vector_product(z, A)
        return jnp.sum(log_prob), log_prob
    (_, loglikelihood), grad = jax.value_and_grad(fun, has_aux=True)(flatten_z, cov)
    return loglikelihood, grad.reshape(y.shape)



class MCMCScoreEstimator:
    """Markov-Chain-Monte-Carlo scores estimators"""

    def __init__(self, step_size, n_mcmc_samples, reparametrize=False, return_nabla_log_p_t=False, target_acceptance=0.75,
                 use_gradient_observable=False, use_last_mcmc_iterate=True, n_mcmc_chains=1, keep_mcmc_length=-1):
        """Constructor

        Args:
            step_size (float): Step size for the Langevin MCMC
            n_mcmc_samples (int): Number of MCMC samples to run
            reparametrize (bool): Whether to reparametrize the posterior (default is False)
            return_nabla_log_p_t (bool): Whether to directly return an estimation of nabla_log_p_t or not (default is False)
            log_prob_and_grad (function): Function returning the log-likelihood of the target and its gradient
                (set to None if you want to use ULA)
            log_prob_grad (function): Function returning the log-likelihood of the target
                (set to None if you want to use MALA)
            target_acceptance (float): Target acceptance rate for MALA (default is 0.75)
            use_gradient_observable (bool): Whether to use the gradient of the target as an observable
                (default is False)
            use_last_mcmc_iterate (bool): Initialize MCMC chain with the last MCMC result (default is True)
            n_mcmc_chains (int): Number of parrallel MCMC chains (default is 1)
            keep_mcmc_length (int): Number of MCMC samples to use (default is -1 which means that everything is kept)
        """

        self.reparametrize = reparametrize
        self.default_step_size = step_size
        self.step_size = step_size
        self.use_last_mcmc_iterate = use_last_mcmc_iterate
        self.last_mcmc_iterate = None
        self.return_nabla_log_p_t = return_nabla_log_p_t
        self.n_mcmc_samples = n_mcmc_samples
        self.keep_mcmc_length = self.n_mcmc_samples if keep_mcmc_length < 0 else keep_mcmc_length
        self.n_mcmc_chains = n_mcmc_chains
        self.target_acceptance = target_acceptance
        self.use_gradient_observable = use_gradient_observable

    def reset(self):
        """Reset the step size adaptation and the last mcmc iterate"""
        self.step_size = self.default_step_size
        self.last_mcmc_iterate = None

    # def get_log_prob_grad(self, x):
    #     """Computes the gradient of the target's log-likelihood

    #     Args:
    #         x (jnp.ndarray): Input states

    #     Returns:
    #         grad (jnp.ndarray with the same shape as x): Gradients
    #     """
    #     flatten_shape = x.shape,(-1, *x.shape[2:])
    #     if self.log_prob_and_grad is not None:
    #         ret = self.log_prob_and_grad(x.reshape((-1, *flatten_shape)))[1]
    #     else:
    #         ret = self.log_prob_grad(x.reshape((-1, *flatten_shape)))
    #     return ret.reshape(x.shape)

    def cond_score_reparam(self, z, y, t, sigma, alpha, log_prob_and_grad):
        """Score of p_t(z | y) (with unnormalized likelihood if log_prob_and_grad is not None)

        Args:
            z (jnp.ndarray): Latent variable
            y (jnp.ndarray): Observed data
            t (float): Current time
            sigma (float): Value of sigma
            alpha (Alpha): Alpha object

        Returns:
            log_prob (jnp.ndarray): Log-likelihood of the conditional distribution
            grad (jnp.ndarray): Gradient of the log-likelihood of the target distribution
        """
        sum_indexes = tuple([i+1 for i in range(len(z.shape)-1)])
        log_prob_pi, grad_pi = log_prob_and_grad((y / alpha.alpha(t)) + (sigma * z / alpha.g(t)))
        log_prob = log_prob_pi - 0.5 * jnp.sum(jnp.square(z), axis=sum_indexes)
        grad = (sigma * grad_pi / alpha.g(t)) - z
        return log_prob, grad

    def cond_score_non_reparam(self, x, y, t, sigma, alpha, log_prob_and_grad):
        """Score of p_t(x | y) (with unnormalized likelihood if log_prob_and_grad is not None)

        Args:
            x (jnp.ndarray): Latent variable
            y (jnp.ndarray): Observed data
            t (float): Current time
            sigma (float): Value of sigma
            alpha (Alpha): Alpha object

        Returns:
            log_prob (jnp.ndarray): Log-likelihood of the conditional distribution
            grad (jnp.ndarray): Gradient of the log-likelihood of the target distribution
        """
        sum_indexes = tuple([i+1 for i in range(len(x.shape)-1)])
    
        log_prob_pi, grad_pi = log_prob_and_grad(x)
        log_prob = log_prob_pi - 0.5 * jnp.sum(jnp.square(alpha.alpha(t) * x - y), axis=sum_indexes) / (jnp.square(sigma) * t)
        grad = grad_pi + (alpha.g(t) / jnp.square(sigma)) * ((y / jnp.sqrt(t)) - alpha.g(t) * x)
        return log_prob, grad

    def cond_score(self, w, y, t, sigma, alpha, log_prob_and_grad):
        """Score of p_t(x = w| y) or p_t(z = w| y)

        Args:
            w (jnp.ndarray): Latent variable
            y (jnp.ndarray): Observed data
            t (float): Current time
            sigma (float): Value of sigma
            alpha (Alpha): Alpha object

        Returns:
            log_prob (jnp.ndarray): Log-likelihood of the conditional distribution
            grad (jnp.ndarray): Gradient of the log-likelihood of the target distribution
        """
        
        if self.reparametrize:
            return self.cond_score_reparam(w, y, t, sigma, alpha, log_prob_and_grad)
        else:
            return self.cond_score_non_reparam(w, y, t, sigma, alpha, log_prob_and_grad)
        # # use lax.cond
        # return lax.cond(self.reparametrize, lambda _: self.cond_score_reparam(w, y, t, sigma, alpha, log_prob_and_grad), 
        #                 lambda _: self.cond_score_non_reparam(w, y, t, sigma, alpha, log_prob_and_grad), operand=None)


    # @jit(static_argnames=('log_prob_and_grad','log_prob_grad'))
    def sample(self, x0, step_size, target_fn, manual_n_steps=None):
        """Sample a given target distribution using ULA or MALA

        Args:
            x0 (jnp.ndarray): Initial states
            step_size (float): Step size for Langevin
            target_fn (function): Target distribution (only gradient or with log-likelihood)
            manual_n_steps (int): Manual number of MCMC steps (default is None)

        Returns:
            xs (jnp.ndarray): MCMC samples
        """
        rng_key = jax.random.PRNGKey(0)
        xs, new_step_size = mala_mcmc(
            x0,
            step_size,
            target_fn,
            self.n_mcmc_samples if manual_n_steps is None else manual_n_steps,
            rng_key,
            return_intermediates=True,
            target_acceptance=self.target_acceptance
        )
        self.step_size = new_step_size # TODO: check the jax compilation issue
        return xs

    # @jax.jit
    def __call__(self, y, t, sigma, alpha, model_param, last_mcmc_iterate=None):
        """Markov-Chain-Monte-Carlo estimator for the score of the noise distribution

            if self.use_gradient_observable is True, the gradient of the target distribution is used as an observable

        Args:
            y (torch.Tensor of shape (batch_size, *data_shape)): Sample for score evaluation
            t (float): Current time
            sigma (float): Value of sigma
            alpha (alphas.Alpha): Alpha object

        Returns:
            sigma_sq_score (torch.Tensor of shape (batch_size, *data_shape)): Score of the noising distribution (times sigma squared)
        """

        # Reshape y if needed
        orig_shape = y.shape
        # if self.n_mcmc_chains > 1:
        y = jnp.tile(y, (self.n_mcmc_chains, 1, *(1,) * (len(y.shape) - 1))).reshape((-1, *y.shape[1:]))
        log_prob_and_grad = lambda z: get_log_prob_and_grad(z, y, t, sigma, alpha, model_param)

        # Initial sample
        if self.use_last_mcmc_iterate and last_mcmc_iterate is not None:
            x0 = last_mcmc_iterate
        else:
            if self.reparametrize:
                x0 = jnp.zeros_like(y / alpha.alpha(t))
            else:
                x0 = y / alpha.alpha(t)

        # Initialize the very first step size of MALA
        if (isinstance(self.step_size, type(self.default_step_size))) and (self.step_size == self.default_step_size):
            # Run for a long time
            x0 = self.sample(x0, self.step_size, lambda x: self.cond_score(x, y, t, sigma, alpha, log_prob_and_grad), manual_n_steps=50 * self.n_mcmc_samples)[-1].copy()
        
        # Sample with MCMC starting
        xs = self.sample(x0, self.step_size, lambda x: self.cond_score(x, y, t, sigma, alpha, log_prob_and_grad))
        xs = xs[-self.keep_mcmc_length:]
        
        # # Store the last MCMC step
        # if self.use_last_mcmc_iterate:
        #     last_mcmc_iterate = xs[-1] #TODO: jax compilation issue: change on global variable
        
        # Compute the gradient of the samples
        if self.use_gradient_observable:
            if self.reparametrize:
                grad_xs = log_prob_and_grad((y / alpha.alpha(t)) + (sigma * xs / alpha.g(t)))
            else:
                grad_xs = log_prob_and_grad(xs)
            grad_xs = grad_xs[-self.keep_mcmc_length:]

        # Compute the means
        if self.use_gradient_observable:
            grad_xs_mean = grad_xs.mean(axis=0)
        xs_mean = xs.mean(axis=0)

        # if self.n_mcmc_chains > 1:
        if self.use_gradient_observable:
            grad_xs_mean = grad_xs.reshape((-1, *orig_shape)).mean(axis=0)
        xs_mean = xs.reshape((-1, *orig_shape)).mean(axis=0)

        # Estimate the score
        if self.return_nabla_log_p_t:
            if self.reparametrize:
                if self.use_gradient_observable:
                    return grad_xs_mean / alpha.alpha(t)
                else:
                    return xs_mean / (sigma * jnp.sqrt(t))
            else:
                if self.use_gradient_observable:
                    return grad_xs_mean / alpha.alpha(t)
                else:
                    return (alpha.alpha(t) * xs_mean - y) / (jnp.square(sigma) * t)
        else:
            if self.use_gradient_observable:
                return grad_xs_mean
            else:
                return xs_mean