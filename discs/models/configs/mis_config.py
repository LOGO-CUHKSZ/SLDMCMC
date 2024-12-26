"""Config file for graph models for mis problem."""
from ml_collections import config_dict

def get_config():
  model_config = config_dict.ConfigDict(
      dict(
          name='mis',
          graph_type='er_density',
          cfg_str='r-0.25',
          data_root='/mnt/data1/wcg/DISCS-DATA/sco/',
          penalty=1.001,
      )
  )
  model_config['save_dir_name'] = model_config['name']
  return model_config
