# import math
import numpy as np
import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import einsum
# from einops import repeat, rearrange
# from inspect import isfunction
import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Literal

from models.ddpm import DDPM
from models.unet import UNetModel


def get_device():

    if torch.cuda.is_available():
    
        device = torch.device("cuda")
        print(f'Using device: {torch.cuda.get_device_name(device)}')
        print(f'Using device: {device}')
    
    else:
    
        device = torch.device("cpu")
        print('Using cpu')

    return device

def load_model(params, weight_path, device: str = "cuda:0", load_weight: bool = False):
    unet_model = UNetModel(params['UNetModel'], device).to(device)
    model = DDPM(unet_model, False, device, params['DDPM']).to(device)
    
    if load_weight:
        state_dict = torch.load(weight_path)
        model.load_state_dict(state_dict)

    return model

def save_model(model, path):

    if not isinstance(path, Path):
        Path(path)
    torch.save(model.state_dict(), path)

class HandParams:

    _NORMALIZE_LOWER = -1.
    _NORMALIZE_UPPER = 1.

    def __init__(self, hand_info_path = 'params/sr_dex_hand_limits.yaml', device = 'cpu'):
        
        with open(hand_info_path, encoding="utf-8") as grasp_config_file:
            joint_limit_yaml = yaml.load(grasp_config_file, Loader=yaml.FullLoader)

        self._joint_names = ['WRJ2', 'WRJ1', 'FFJ4', 'FFJ3', 'FFJ2', 'FFJ1', 
                        'MFJ4', 'MFJ3', 'MFJ2', 'MFJ1', 
                        'RFJ4', 'RFJ3', 'RFJ2', 'RFJ1', 
                        'LFJ5', 'LFJ4', 'LFJ3', 'LFJ2', 'LFJ1', 
                        'THJ5', 'THJ4', 'THJ3', 'THJ2', 'THJ1']

        joint_min_values = dict(zip(joint_limit_yaml['joint_names'], joint_limit_yaml['urdf_joint_values']['joint_min_value']))
        joint_max_values = dict(zip(joint_limit_yaml['joint_names'], joint_limit_yaml['urdf_joint_values']['joint_max_value']))

        self._joint_angle_lower = torch.tensor([joint_min_values[f'rh_{joint}'] for joint in self._joint_names]).to(device=device)
        self._joint_angle_upper = torch.tensor([joint_max_values[f'rh_{joint}'] for joint in self._joint_names]).to(device=device)

        self._global_trans_lower = torch.tensor(joint_limit_yaml['global_lower']).to(device=device)
        self._global_trans_upper = torch.tensor(joint_limit_yaml['global_upper']).to(device=device)
        # self._global_trans_lower = torch.tensor([-0.13128923, -0.10665303, -0.45753425]).to(device=device)
        # self._global_trans_upper = torch.tensor([0.12772022, 0.22954416, -0.21764427]).to(device=device)

    def get_joint_limits(self):
        return self._joint_angle_lower, self._joint_angle_upper

    def get_global_limits(self):
        return self._global_trans_lower, self._global_trans_upper

    # def trans_normalize(self, global_trans: torch.Tensor):
    #     global_trans_norm = torch.div((global_trans - self._global_trans_lower), (self._global_trans_upper - self._global_trans_lower))
    #     global_trans_norm = global_trans_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    #     return global_trans_norm

    # def trans_denormalize(self, global_trans: torch.Tensor):
    #     global_trans_denorm = global_trans + (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    #     global_trans_denorm /= (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER)
    #     global_trans_denorm = global_trans_denorm * (self._global_trans_upper - self._global_trans_lower) + self._global_trans_lower
    #     return global_trans_denorm

    # def angle_normalize(self, joint_angle: torch.Tensor):
    #     joint_angle_norm = torch.div((joint_angle - self._joint_angle_lower), (self._joint_angle_upper - self._joint_angle_lower))
    #     joint_angle_norm = joint_angle_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    #     return joint_angle_norm

    # def angle_denormalize(self, joint_angle: torch.Tensor):
    #     joint_angle_denorm = joint_angle + (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    #     joint_angle_denorm /= (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER)
    #     joint_angle_denorm = joint_angle_denorm * (self._joint_angle_upper - self._joint_angle_lower) + self._joint_angle_lower
    #     return joint_angle_denorm

@dataclass
class HandParamsT:
    joint_names: list[str]
    joint_angle_lower: np.ndarray
    joint_angle_upper: np.ndarray
    hand_trans_lower: np.ndarray
    hand_trans_upper: np.ndarray
    device: str

    normalize_x: bool = True
    normalize_x_trans: bool = True
    num_points: 2048
    use_normal: bool = True
    data_path: Path = "datasets/Realdex/Realdex"
    pcds_nors_pattern: str
    data_pattern: str

    d_x: int = 27
    d_model: int = 512
    time_embed_mult: int = 2
    nblocks: int = 4
    transformer_depth: int = 1
    resblock_dropout: float = 0.0
    transformer_num_heads: int = 8
    transformer_dim_head: int = 64
    transformer_dropout: float = 0.1
    transformer_mult_ff: int = 2
    context_dim: int = 512
    use_position_embedding: bool = False
    freeze_scene_model: bool = False

    steps: int = 100
    beta: list[str] = [0.0001, 0.01]
    beta_schedule: Literal['linear'] = 'linear'
    s: float = 0.008
    opt_interval: int = 1
    rand_t_type: Literal['half'] = 'half'
    loss_type: Literal['l1'] = 'l1'

    urdf_assets_file: Path = "assets/sr_description/urdf_assets_meta.json"