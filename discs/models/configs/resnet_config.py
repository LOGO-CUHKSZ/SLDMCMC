"""Config file for resnet."""

from ml_collections import config_dict
import os

def get_config():
  current_file_path = os.path.dirname(os.path.abspath(__file__))
  data_root = os.path.join(current_file_path, '../../../DISCS-DATA/BINARY_EBM/dynamic_mnist-64')
  model_config = dict(
          name='resnet',
          visualize = True,
          data_path=data_root,
          num_categories=2,
          )
  return config_dict.ConfigDict(model_config)

