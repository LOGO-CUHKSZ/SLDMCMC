"""Main Config Structure."""

from ml_collections import config_dict
import os

def get_config():
  """Get common config sketch."""
  current_file_path = os.path.dirname(os.path.abspath(__file__))
  save_root = os.path.join(current_file_path, '../../results')
  general_config = dict(
      model=dict(
          name='',
          data_root='sco',
      ),
      sampler=dict(
          name='',
      ),
      experiment=dict(
          name='Sampling_Experiment',
          evaluator='ess_eval',
          num_models=1,
          batch_size=100,
          chain_length=100000,
          ess_ratio=0.5,
          run_parallel=True,
          get_additional_metrics=False,
          shuffle_buffer_size=0,
          log_every_steps=1000,
          plot_every_steps=10,
          save_root=save_root,
          fig_folder='',
          save_every_steps=10000,
          save_samples=False,
          get_estimation_error=False,
          use_tqdm=False,
          co_opt_prob=False,
          window_size=10,
          window_stride=10,
          use_wandb=False,
      ),
  )
  return config_dict.ConfigDict(general_config)
