"""Config file for graph models for normcut problem."""
from ml_collections import config_dict
import os

def get_config():
  current_file_path = os.path.dirname(os.path.abspath(__file__))
  data_root = os.path.join(current_file_path, '../../../DISCS-DATA/sco')
  model_config = config_dict.ConfigDict(
      dict(
          name='normcut',
          graph_type='nets',
          cfg_str='r-MNIST',
          data_root=data_root,
          stype='quad',
      )
  )
  model_config['save_dir_name'] = model_config['name']
  return model_config
