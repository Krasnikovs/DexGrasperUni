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
import urdf_parser_py.urdf as URDF_PARSER
from urdf_parser_py.urdf import (URDF, Box, Cylinder, Mesh, Sphere)
import open3d as o3d
from scipy.spatial.transform import Rotation
import pytorch_kinematics as pk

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

def load_model(params, metadata, weight_path, load_weight: bool = False):
    unet_model = UNetModel(params.unet_params, device=params.device).to(params.device)
    model = DDPM(unet_model, False, params=params.ddpm_params, metadata=metadata, device=params.device).to(params.device)
    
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
    hand_limit_path: str = ""

    urdf_assets_file: Path = "assets/sr_description/mujoco_models/urdfs/shadowhand_motor_plus.urdf"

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
            hand_limit_path = params['hand_limit_path'],
            **hand_params,
            **params["dataset"],
            **params["train"],
            device=device
        )

class HandMetadata:

    class Joints:
        def __init__(self, names, lower, upper):
            self.names = names
            self.lower = lower
            self.upper = upper

    class Translate:
        def __init__(self, lower, upper):
            self.lower = lower
            self.upper = upper

    def __init__(self, params: HandParamsT):

        self.shape_create = {
            Box: self.create_box,
            Cylinder: self.create_cylinder,
            Sphere: self.create_sphere
        }

        load_geom = {
            Mesh: self.load_mesh,
            Box: self.load_shape,
            Cylinder: self.load_shape,
            Sphere: self.load_shape
        }

        self.device = params.device
        # self.batch_size = params.batch_size

        hand_limits = yaml.load(Path(params.hand_limit_path).open('rb'), yaml.Loader)
        # np.array([hand_limits["joint_min_value"], hand_limits["joint_max_value"]])
        self.joint_limits = self.Joints(
            hand_limits["joint_names"], 
            np.array(hand_limits["joint_min_value"], dtype=np.float32), 
            np.array(hand_limits["joint_max_value"], dtype=np.float32))

        # self.global_lower = np.array(hand_limits["global_lower"])
        # self.global_upper = np.array(hand_limits["global_upper"])

        self.translate_limits = self.Translate(
            np.array(hand_limits["global_lower"], dtype=np.float32),
            np.array(hand_limits["global_upper"], dtype=np.float32)
        )
        
        self.robot = pk.build_chain_from_urdf(open(params.urdf_assets_file).read()).to(dtype=torch.float, device=self.device)
        # self.robot_full = URDF_PARSER.URDF.from_xml_file(params.urdf_assets_file)

        self.collision_points = {}
        self.visual_points = {}
        self.visual_normals = {}
        urdf_info = URDF.from_xml_string(open(params.urdf_assets_file).read())

        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        for i_link, link in enumerate(urdf_info.links):

            if len(link.visuals) == 0 and len(link.collisions) == 0:
                continue

            vis_mesh = o3d.geometry.TriangleMesh()

            for vis in link.visuals:
                geom = load_geom[type(vis.geometry)](vis)

                vis_mesh += geom

            vis_pcd = vis_mesh.sample_points_uniformly(number_of_points=int(len(vis_mesh.vertices)*0.5), use_triangle_normal=True)

            vis_pts = np.asarray(vis_pcd.points)

            self.visual_points[link.name] = torch.from_numpy(vis_pts).to(
                params.device, dtype=torch.float32).unsqueeze(0).repeat(params.batch_size, 1, 1)
            # self.visual_normals[link.name] = torch.from_numpy(vis_pcd.normals).to(
            #     params.device, dtype=torch.float32).unsqueeze(0).repeat(params.batch_size, 1, 1)
            
            col_mesh = o3d.geometry.TriangleMesh()

            for col in link.collisions:
                geom = load_geom[type(col.geometry)](col)

                col_mesh += geom

            col_pcd = col_mesh.sample_points_uniformly(number_of_points=int(len(col_mesh.vertices)*0.5), use_triangle_normal=True)

            col_pts = np.asarray(col_pcd.points)

            self.collision_points[link.name] = torch.from_numpy(col_pts).to(
                params.device, dtype=torch.float32).unsqueeze(0).repeat(params.batch_size, 1, 1)

    @property
    def limits(self) -> np.ndarray:
        return self.translate_limits, self.joint_limits

    @property
    def limits(self) -> np.ndarray:
        return self.translate_limits, self.joint_limits

    def load_mesh(self, geometry):

        try:
            rotation = Rotation.from_euler('xyz', geometry.origin.rpy).as_matrix()
            translation = np.array(geometry.origin.xyz)
        except AttributeError:
            rotation = np.identity(3)
            translation = np.array([0, 0, 0])

        try:
            scale = np.array(
                geometry.geometry.scale).reshape([1, 3])
        except:
            scale = np.array([[1, 1, 1]])

        filename = geometry.geometry.filename.replace('package://', 'assets/')

        mesh = o3d.io.read_triangle_mesh(filename)
        mesh.scale(scale[0,0], center=np.zeros(3))

        mesh.compute_triangle_normals()

        mesh.translate(translation, relative=True)
        mesh.rotate(rotation)

        return mesh

    def load_shape(self, geometry):

        try:
            rotation = Rotation.from_euler('xyz', geometry.origin.rpy).as_matrix()
            translation = np.array(geometry.origin.xyz)
        except AttributeError:
            rotation = np.identity(3)
            translation = np.array([0, 0, 0])

        try:
            scale = np.array(
                geometry.geometry.scale).reshape([1, 3])
        except:
            scale = np.array([[1, 1, 1]])

        mesh = self.shape_create[type(geometry.geometry)](geometry)

        mesh.compute_triangle_normals()

        mesh.translate(translation, relative=True)
        mesh.rotate(rotation)

        return mesh

    def create_cylinder(self, geometry):
        r = geometry.geometry.radius
        h = geometry.geometry.length
        return o3d.geometry.TriangleMesh.create_cylinder(r, h)

    def create_box(self, geometry):
        w, h, d = geometry.geometry.size
        return o3d.geometry.TriangleMesh.create_box(w, h, d)

    def create_sphere(self, geometry):
        r = geometry.geometry.radius
        return o3d.geometry.TriangleMesh.create_sphere(r)
