"""Config file for graph models for maxcut problem."""
from ml_collections import config_dict
import os

def get_config():
  current_file_path = os.path.dirname(os.path.abspath(__file__))
  data_root = os.path.join(current_file_path, '../../../DISCS-DATA/sco')
  model_config = config_dict.ConfigDict(
      dict(
          name='maxcut',
          graph_type='er',
          cfg_str='r-er-0.15-n-1024-1100',
          data_root=data_root,
      )
  )
  model_config['save_dir_name'] = model_config['name']
  return model_config
