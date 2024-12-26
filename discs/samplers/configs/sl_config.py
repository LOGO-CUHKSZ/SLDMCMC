from ml_collections import config_dict
import importlib

def get_config():
  sampler_config = dict(
      name='sl',
      algorithm_name='geometric_2_1', # classic, geometric_1_1, geometric_2_1
      epsilon=1e-4,
      epsilon_end=1e-2,
      T=100,
      K=1024,
      sa_freq=10,
      num_restarts=1,
      batch_size=100,

      mcmc_step_size=1e-5,
      n_mcmc_chains=1,
      n_mcmc_steps=1000,

      use_snr_discretization=True,
      use_exponential_integrator=True,
      use_logarithmic_discretization=False,
      score_type='mc',
      target_acceptance=.75, 
      init_mcmc_factor=1,
  )
  return config_dict.ConfigDict(sampler_config)