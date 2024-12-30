"""Config file for graph models for mis problem."""
from ml_collections import config_dict
import os

def get_config():
  current_file_path = os.path.dirname(os.path.abspath(__file__))
  data_root = os.path.join(current_file_path, '../../../DISCS-DATA/sco')
  model_config = config_dict.ConfigDict(
      dict(
          name='mis',
          graph_type='er_density',
          cfg_str='r-0.25',
          data_root=data_root,
          penalty=1.001,
      )
  )
  model_config['save_dir_name'] = model_config['name']
  return model_config
