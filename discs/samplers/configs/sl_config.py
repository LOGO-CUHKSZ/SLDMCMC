from ml_collections import config_dict
import importlib

def get_config():
  sampler_config = dict(
      name='sl',
      algorithm_name='geometric_2_1', # classic, geometric_1_1, geometric_2_1
      epsilon=1e-1,
      epsilon_end=1e-2,
      use_snr_discretization=True,
      use_exponential_integrator=True,
      use_logarithmic_discretization=False,
      T=100,
      K=100,
      # batch_size=32,

      dmcmc_name='path_auxiliary',
      n_mcmc_steps=10,
  )
  return config_dict.ConfigDict(sampler_config)