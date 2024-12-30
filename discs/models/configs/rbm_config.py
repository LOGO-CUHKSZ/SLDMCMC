"""Config file for rbms."""
from ml_collections import config_dict
import os

def get_config():
  current_file_path = os.path.dirname(os.path.abspath(__file__))
  data_root = os.path.join(current_file_path, '../../../DISCS-DATA/RBM_DATA/fashion_mnist-4-50/')
  model_config = dict(
          name='rbm',
          visualize = True,
          data_path=data_root,
          num_categories=4,
          )
  return config_dict.ConfigDict(model_config)
