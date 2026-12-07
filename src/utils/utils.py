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
from dataclasses import dataclass, InitVar
from typing import Optional, Literal

from models.ddpm import DDPM, DDPMParams
from models.unet import UNetModel, UNetParams
from optimizer.grasp_with_object import GraspWithObjectParams


def get_device():

    if torch.cuda.is_available():
    
        device = torch.device("cuda")
        print(f'Using device: {torch.cuda.get_device_name(device)}')
        print(f'Using device: {device}')
    
    else:
    
        device = torch.device("cpu")
        print('Using cpu')

    return device

def load_model(params, weight_path, load_weight: bool = False):
    unet_model = UNetModel(params.unet_params, device=params.device).to(params.device)
    model = DDPM(unet_model, False, params=params.ddpm_params, device=params.device).to(params.device)
    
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

        joint_min_values = dict(zip(joint_limit_yaml['joint_names'], joint_limit_yaml['joint_min_value']))
        joint_max_values = dict(zip(joint_limit_yaml['joint_names'], joint_limit_yaml['joint_max_value']))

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

    def trans_normalize(self, global_trans: torch.Tensor):
        global_trans_norm = torch.div((global_trans - self._global_trans_lower), (self._global_trans_upper - self._global_trans_lower))
        global_trans_norm = global_trans_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
        return global_trans_norm

    def trans_denormalize(self, global_trans: torch.Tensor):
        global_trans_denorm = global_trans + (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
        global_trans_denorm /= (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER)
        global_trans_denorm = global_trans_denorm * (self._global_trans_upper - self._global_trans_lower) + self._global_trans_lower
        return global_trans_denorm

    def angle_normalize(self, joint_angle: torch.Tensor):
        joint_angle_norm = torch.div((joint_angle - self._joint_angle_lower), (self._joint_angle_upper - self._joint_angle_lower))
        joint_angle_norm = joint_angle_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
        return joint_angle_norm

    def angle_denormalize(self, joint_angle: torch.Tensor):
        joint_angle_denorm = joint_angle + (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
        joint_angle_denorm /= (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER)
        joint_angle_denorm = joint_angle_denorm * (self._joint_angle_upper - self._joint_angle_lower) + self._joint_angle_lower
        return joint_angle_denorm

@dataclass
class HandParamsT:
    class Limits:
        def __init__(self, lower, upper):
            self.lower = lower
            self.upper = upper

    ddpm_params: Optional[DDPMParams]
    unet_params: Optional[UNetParams]
    grasp_with_object_params: Optional[GraspWithObjectParams]

    joint_names: list
    joint_min_value: InitVar[np.ndarray]
    joint_max_value: InitVar[np.ndarray]
    global_lower: InitVar[np.ndarray]
    global_upper: InitVar[np.ndarray]
    device: str

    batch_size: int = 128
    num_workers: int = 0
    epochs: int = 3000
    lr: float = 1e-4

    normalize_x: bool = True
    normalize_x_trans: bool = True
    num_points: int = 2048
    use_normal: bool = True
    data_path: Path = "datasets/Realdex/Realdex"
    pcds_nors_pattern: str = "object_pcds_nors.pkl"
    data_pattern: str = "realdex_shadowhand_downsample.pt"

    urdf_assets_file: Path = "assets/sr_description/urdf_assets_meta.json"

    def __post_init__(
        self,
        joint_min_value: np.ndarray,
        joint_max_value: np.ndarray,
        global_lower: np.ndarray,
        global_upper: np.ndarray
        ):
        self.hand_limits = self.Limits(
            np.concat([global_lower, joint_min_value]),
            np.concat([global_upper, joint_max_value])
        )

    @property
    def limits(self) -> np.ndarray:
        return self.hand_limits

    @classmethod
    def from_dict(cls, params: dict):

        params['hand_limit_path']

        return cls

    @classmethod
    def from_yaml(cls, path: Path, device = "cuda:0"):

        params = yaml.load(path.open('rb'), yaml.Loader)
        hand_params = yaml.load(Path(params['hand_limit_path']).open('rb'), yaml.Loader)

        return cls(
            ddpm_params = DDPMParams(**params['DDPM']) if 'DDPM' in params else DDPMParams,
            unet_params = UNetParams(**params['UNetModel']) if 'UNetModel' in params else UNetParams,
            grasp_with_object_params = GraspWithObjectParams(**params['GraspWithObject']) if 'GraspWithObject' in params else GraspWithObjectParams,
            **hand_params,
            **params["dataset"],
            **params["train"],
            device=device
        )

class HandMetadata:
    def __init__(self):


        if robot_name == 'shadowhand':
            self.palm_toward = torch.tensor([0., -1., 0., 0.], device=self.device).reshape(1, 1, 4).repeat(self.batch_size, 1, 1)
        else:
            raise NotImplementedError

        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        self.collision_points = {}
        self.surface_points = {}
        self.surface_points_normal = {}
        urdf_info = URDF.from_xml_string(open(urdf_filename).read())

        for i_link, link in enumerate(urdf_info.links):

            if len(link.visuals) == 0:
                continue

            if type(link.visuals[0].geometry) == Mesh:
                # print(link.visuals[0])
                if robot_name == 'shadowhand' or robot_name == 'allegro' or robot_name == 'barrett':
                    # filename = link.visuals[0].geometry.filename.split('/')[-1]
                    filename = link.visuals[0].geometry.filename.replace('package://', 'assets/')
                elif robot_name == 'allegro':
                    filename = f"{link.visuals[0].geometry.filename.split('/')[-2]}/{link.visuals[0].geometry.filename.split('/')[-1]}"
                else:
                    filename = link.visuals[0].geometry.filename
                mesh = o3d.io.read_triangle_mesh(filename)
                # mesh = o3d.io.read_triangle_mesh(os.path.join(mesh_path, filename))
            elif type(link.visuals[0].geometry) == Cylinder:
                r = link.visuals[0].geometry.radius
                h = link.visuals[0].geometry.length
                mesh = o3d.geometry.TriangleMesh.create_cylinder(r, h)
            elif type(link.visuals[0].geometry) == Box:
                w, h, d = link.visuals[0].geometry.size
                mesh = o3d.geometry.TriangleMesh.create_box(w, h, d)
            elif type(link.visuals[0].geometry) == Sphere:
                r = link.visuals[0].geometry.radius
                mesh = o3d.geometry.TriangleMesh.create_sphere(r)
            else:
                print(type(link.visuals[0].geometry))
                raise NotImplementedError

    def load_mesh(self):
        filename = link.visuals[0].geometry.filename.replace('package://', 'assets/')
        mesh = o3d.io.read_triangle_mesh(filename)