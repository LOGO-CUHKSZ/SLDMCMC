"""Main script for sampling based experiments."""
import importlib
from absl import app
from absl import flags
from discs.common import configs as common_configs
from discs.common import utils
import discs.common.experiment_saver as saver_mod
from ml_collections import config_flags
import datetime
import wandb
import os

FLAGS = flags.FLAGS
_EXPERIMENT_CONFIG = config_flags.DEFINE_config_file(
    'config', './discs/common/configs.py'
)
_MODEL_CONFIG = config_flags.DEFINE_config_file('model_config')
_SAMPLER_CONFIG = config_flags.DEFINE_config_file('sampler_config')
_RUN_LOCAL = flags.DEFINE_boolean('run_local', False, 'if runnng local')

# experiment config
flags.DEFINE_boolean('use_wandb', False, 'Whether to use wandb for logging')
flags.DEFINE_boolean('set_wandb_name', False, 'Whether to set wandb name')
flags.DEFINE_boolean('test_time', False, 'Whether to test time, sync jax output')
flags.DEFINE_string('wandb_des', None, 'Whether to use wandb description')
flags.DEFINE_string('exp_des', None, 'description for the experiment')


flags.DEFINE_string('batch_size', None, 'Batch size for the experiment')
flags.DEFINE_string('chain_length', None, 'Chain length for the experiment')
flags.DEFINE_string('init_temperature', None, 'Initial temperature for the experiment')
flags.DEFINE_string('final_temperature', None, 'Final temperature for the experiment')
flags.DEFINE_string('decay_rate', None, 'Decay rate for the experiment')
flags.DEFINE_string('log_every_steps', None, 'log freq for the experiment')


# model config
flags.DEFINE_string('graph_type', None, 'Graph type for the model')
flags.DEFINE_string('cfg_str', None, 'Configuration string for the model')

# sampler config especially for sl
flags.DEFINE_string('algorithm_name', 'geometric_2_1', 'Algorithm name for the sampler')
flags.DEFINE_string('T', None, 'specific T value for classi alpha')
flags.DEFINE_string('epsilon', '1e-1', 'Epsilon value for the sampler ')
flags.DEFINE_string('epsilon_end', '1e-2', 'Epsilon end value for the sampler')
flags.DEFINE_boolean('use_snr_discretization', False, 'Whether to use SNR discretization')
flags.DEFINE_boolean('use_logarithmic_discretization', False, 'Whether to use logarithmic discretization')

flags.DEFINE_string('K', '1024', 'MCMC steps ratio for the sampler')
flags.DEFINE_string('min_mcmc_steps', '6', 'MCMC steps ratio for the sampler')
flags.DEFINE_string('mcmc_step_decay_rate', '0.05', 'Sigma value for the sampler')
flags.DEFINE_string('mcmc_sample_ratio', '0.5', 'MCMC sample ratio for the sampler')


flags.DEFINE_string('dmcmc_name', 'path_auxiliary', 'DMCMC name for the sampler')
flags.DEFINE_string('sigma', '10.', 'Sigma value for the sampler')


def update_save_dir(config):
  if _RUN_LOCAL.value:
    model_save_folder = config.model.get('save_dir_name', config.model.name)
    sampler_save_folder = config.sampler.get('save_dir_name', config.sampler.name)
    graph_type = config.model.get('graph_type', None)
    cfg_str = config.model.get('cfg_str', None)
    if graph_type:
      if cfg_str:
        extra_info = f'{graph_type}_{cfg_str}'
      else:
        extra_info = f'{graph_type}'
    else:
      if cfg_str:
        extra_info = f'{cfg_str}'
      else:
        extra_info = ''
    if extra_info!='':
      save_root = './results/' + model_save_folder + '/' + extra_info + '/' + sampler_save_folder
    else:
      save_root = './results/' + model_save_folder + '/' + sampler_save_folder
    time_stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    if config.experiment.exp_des is not None:
      save_root = save_root + '/' + config.experiment.exp_des
    else:
      save_root = save_root + '/' + time_stamp
    # judge save_root/results.pkl exists, if exists, exit the program
    if os.path.exists(save_root + '/results.pkl'):
      print('results.pkl exists, exit the program')
      exit()

    config.experiment.save_root = save_root


def get_main_config():
  """Merge experiment, model and sampler config."""
  config = common_configs.get_config()

  if FLAGS.graph_type is not None:
    config.model.cfg_str = FLAGS.cfg_str
  if (
      'graph_type' not in _MODEL_CONFIG.value
      and 'bert_model' not in _MODEL_CONFIG.value
  ):
    config.update(_EXPERIMENT_CONFIG.value)
  config.sampler.update(_SAMPLER_CONFIG.value)
  config.model.update(_MODEL_CONFIG.value)

  if FLAGS.graph_type is not None:
    config.model.graph_type = FLAGS.graph_type

  if config.model.get('graph_type', None):
    graph_config = importlib.import_module(
        'discs.models.configs.%s.%s'
        % (config.model['name'], config.model['graph_type'])
    )
    if FLAGS.cfg_str is not None:
      config.model.cfg_str = FLAGS.cfg_str

    config.model.update(graph_config.get_model_config(config.model['cfg_str']))
    co_exp_default_config = importlib.import_module(
        'discs.experiment.configs.co_experiment'
    )
    config.experiment.update(co_exp_default_config.get_co_default_config())
    config.update(_EXPERIMENT_CONFIG.value)
    config.experiment.num_models = config.model.num_models

  if config.model.get('bert_model', None):
    config.update(_EXPERIMENT_CONFIG.value)

  # update params w.r.t. the flags
  config.experiment.use_wandb = FLAGS.use_wandb
  config.experiment.set_wandb_name = FLAGS.set_wandb_name
  config.experiment.wandb_des = FLAGS.wandb_des
  config.experiment.exp_des = FLAGS.exp_des
  config.experiment.test_time = FLAGS.test_time

  if FLAGS.batch_size is not None:
    config.experiment.batch_size = int(FLAGS.batch_size)
  if FLAGS.chain_length is not None:
    config.experiment.chain_length = int(FLAGS.chain_length)
  if FLAGS.init_temperature is not None:
    config.experiment.init_temperature = float(FLAGS.init_temperature)
  if FLAGS.final_temperature is not None:
    config.experiment.final_temperature = float(FLAGS.final_temperature)
  if FLAGS.decay_rate is not None:
    config.experiment.decay_rate = float(FLAGS.decay_rate)
  if FLAGS.log_every_steps is not None:
    config.experiment.log_every_steps = int(FLAGS.log_every_steps)

  if config.sampler.name == 'sl':
    config.sampler.algorithm_name = FLAGS.algorithm_name
    if FLAGS.T is not None:
      config.sampler.T = float(FLAGS.T)
    config.sampler.epsilon = float(FLAGS.epsilon)
    config.sampler.epsilon_end = float(FLAGS.epsilon_end)
    config.sampler.use_snr_discretization = FLAGS.use_snr_discretization
    config.sampler.use_logarithmic_discretization = FLAGS.use_logarithmic_discretization
    
    config.sampler.min_mcmc_steps = int(FLAGS.min_mcmc_steps)
    config.sampler.K = int(FLAGS.K)
    config.sampler.mcmc_step_decay_rate = float(FLAGS.mcmc_step_decay_rate)
    config.sampler.mcmc_sample_ratio = float(FLAGS.mcmc_sample_ratio)

    config.sampler.dmcmc_name = FLAGS.dmcmc_name
    config.sampler.sigma = float(FLAGS.sigma)

  return config


def main(_):
  config = get_main_config()
  update_save_dir(config)
  utils.setup_logging(config)

  if config.sampler.name == 'sl':
    config.experiment.log_every_steps = 1

  if config.experiment.get('use_wandb', False):
      wandb_init_args = {
          'project': config.get('wandb_project', 'sldmcmc'),
          'config': config
      }
      
      if FLAGS.set_wandb_name:
          run_name = f"Baseline_{config.sampler.name}_{config.model.name}_{config.model.graph_type}_{config.model.cfg_str}_desc-{config.experiment.wandb_des}"
          wandb_init_args['name'] = run_name
      
      wandb.init(**wandb_init_args)
      
      wandb.config.update({
          "sampler_name": config.sampler.name,
          "model_name": config.model.name,
          "graph_type": config.model.graph_type,
          "cfg": config.model.cfg_str
      })


  # model
  model_mod = importlib.import_module('discs.models.%s' % config.model.name)
  model = model_mod.build_model(config)

  # sampler
  sampler_mod = importlib.import_module(
      'discs.samplers.%s' % config.sampler.name
  )
  sampler = sampler_mod.build_sampler(config)

  # experiment
  experiment_mod = getattr(
      importlib.import_module('discs.experiment.sampling'),
      f'{config.experiment.name}',
  )
  experiment = experiment_mod(config)

  # evaluator
  evaluator_mod = importlib.import_module(
      'discs.evaluators.%s' % config.experiment.evaluator
  )
  evaluator = evaluator_mod.build_evaluator(config)

  # saver
  saver = saver_mod.build_saver(config)

  # chain generation
  experiment.get_results(model, sampler, evaluator, saver)


if __name__ == '__main__':
  app.run(main)