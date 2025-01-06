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

      K = 1024,
      min_mcmc_steps=6,
      mcmc_step_decay_rate=0.05,
      mcmc_sample_ratio=0.5,

      dmcmc_name='path_auxiliary',
      sigma = 1.,
      
      mean_estimator='naive', # naive, exp 
      beta=0.1,

  )
  return config_dict.ConfigDict(sampler_config)