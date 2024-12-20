"""Config file for graph models for maxcut problem."""
from ml_collections import config_dict

def get_config():
  model_config = config_dict.ConfigDict(
      dict(
          name='maxcut',
          graph_type='er',
          cfg_str='r-er-0.15-n-1024-1100',
          data_root='/mnt/data1/wcg/DISCS-DATA/sco/',
      )
  )
  model_config['save_dir_name'] = model_config['name']
  return model_config
