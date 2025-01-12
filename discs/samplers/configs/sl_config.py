from ml_collections import config_dict
import importlib

def get_config():
  sampler_config = dict(
      name='sl',
      algorithm_name='geometric_2_1', # classic, geometric_1_1, geometric_2_1
      epsilon=3e-1,
      epsilon_end=1e-2,
      use_snr_discretization=False,
      use_exponential_integrator=True,
      use_logarithmic_discretization=False,
      T=100,

      K = 1024,
      init_y_ula_step = 10,
      mcmc_steps_in_ula=100,
      mcmc_sample_ratio=0.9,
      sigma = 10.,

      dmcmc_name='path_auxiliary',

  )
  return config_dict.ConfigDict(sampler_config)