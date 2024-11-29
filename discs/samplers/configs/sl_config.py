from ml_collections import config_dict
import importlib

def get_config():
  sampler_config = dict(
      name='sl',
      algorithm_name='classic', # classic, geometric_1_1, geometric_2_1
      sigma=1,
      epsilon=.1,
      epsilon_end=3.32e-03,
      T=150,
      K=10,
      n_mcmc_steps=32,
      use_snr_discretization=True,
      use_exponential_integrator=True,
      use_logarithmic_discretization=False,
      score_type='mc',
      score_est_method='dmala' , # specify the discrete sampling method to approximate the posterior expectation
  )
  # est_sampler_config = importlib.import_module('discs.samplers.config.%s' % sampler_config['score_est_method']).get_config()
  # sampler_config['est_sampler_config'] = est_sampler_config
  return config_dict.ConfigDict(sampler_config)