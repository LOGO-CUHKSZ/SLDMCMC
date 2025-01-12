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

      init_y_ratio = 0.1,
      ula_steps = 10,
      ula_step_asc_ratio = 0.1,
      ula_step_min=4,
      ula_est_mean_ratio=0.9,

      K = 1024,
      dmcmc_step_decay_rate=0.1,
      dmcmc_step_min=6,
      dmcmc_est_mean_ratio=0.9,
      
      sigma = 10.,
      dmcmc_name='path_auxiliary',

  )
  return config_dict.ConfigDict(sampler_config)