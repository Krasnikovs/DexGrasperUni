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
from dataclasses import dataclass, InitVar, field
from typing import Optional, Literal
import urdf_parser_py.urdf as URDF_PARSER
from urdf_parser_py.urdf import (URDF, Box, Cylinder, Mesh, Sphere)
import open3d as o3d
from scipy.spatial.transform import Rotation
import pytorch_kinematics as pk

import pointops

# from models.ddpm import DDPM#, DDPMParams
# from models.unet import UNetModel#, UNetParams
# from optimizer.grasp_with_object import GraspWithObject#, GraspWithObjectParams
from utils.layout import DDPMParams, UNetParams, GraspWithObjectParams, TrainParams

def as_numpy(tensor: torch.tensor):
    return tensor.cpu().detach().numpy()

def get_device():

    if torch.cuda.is_available():
    
        device = torch.device("cuda")
        print(f'Using device: {torch.cuda.get_device_name(device)}')
        print(f'Using device: {device}')
    
    else:
    
        device = torch.device("cpu")
        print('Using cpu')

    return device

# def load_model(params, metadata, weight_path = None, load_weight: bool = False, set_optimizer: bool = False):
#     unet_model = UNetModel(params.unet_params, device=params.device).to(params.device)
#     model = DDPM(unet_model, False, params=params.ddpm_params, metadata=metadata, device=params.device).to(params.device)

#     if set_optimizer:
#         optim = GraspWithObject(params, metadata, device=params.device)
#         model.set_optimizer(optim)
    
#     if weight_path is not None:
#         state_dict = torch.load(weight_path)
#         model.load_state_dict(state_dict)

#     return model

# def save_model(model, path):

#     if not isinstance(path, Path):
#         Path(path)
#     torch.save(model.state_dict(), path)

def normalize(a, limits):
    return ((a - limits.lower) / (limits.upper - limits.lower + np.finfo(float).eps)) * 2 - 1

def denormalize(a, limits):
    return ((a + 1) / 2) * (limits.upper - limits.lower + np.finfo(float).eps) + limits.lower

def ERF_loss(obj_pcd_nor: torch.Tensor, hand_pcd: torch.Tensor): # loss for hand overall distance to object
    """
    Calculate the penalty loss based on point cloud and normal.

    :param obj_pcd_nor: B x N_obj x 6 (object point cloud with normals)
    :param hand_pcd: B x N_hand x 3 (hand point cloud)
    :return: ERF_loss (scalar)
    """

    obj_pcd = obj_pcd_nor[:, :, :3]
    obj_nor = obj_pcd_nor[:, :, 3:6]

    knn_result = pointops.knn_query(
        nsample=1, 
        new_xyz=hand_pcd[0].contiguous(), 
        xyz=obj_pcd[0].contiguous(), 
        new_offset=torch.tensor(hand_pcd.shape[1], device=hand_pcd.device), 
        offset=torch.tensor(obj_pcd.shape[1], device=obj_pcd.device))
    # distances = knn_result[1].unsqueeze(0)
    indices = knn_result[0].unsqueeze(0)

    obj_pcd_grouping = pointops.grouping2(obj_pcd[0].contiguous(), indices.int())
    obj_nor_grouping = pointops.grouping2(obj_nor[0].contiguous(), indices.int())

    hand_obj_signs = ((obj_pcd_grouping - hand_pcd) * obj_nor_grouping).sum(dim=2)
    ERF_loss = torch.abs(hand_obj_signs).mean()
    return ERF_loss

def SPF_loss(dis_points, obj_pcd: torch.Tensor, thres_dis = 0.04 ): # loss for closest hands collsion points to object points
    dis_points = dis_points.to(dtype=torch.float32)
    obj_nor = obj_pcd[:, :, 3:].to(dtype=torch.float32)
    obj_pcd = obj_pcd[:, :, :3].to(dtype=torch.float32)
    knn_result = pointops.knn_query(
        nsample=1, 
        new_xyz=dis_points[0].contiguous(), 
        xyz=obj_pcd[0].contiguous(), 
        new_offset=torch.tensor(dis_points.shape[1], device=dis_points.device), 
        offset=torch.tensor(obj_pcd.shape[1], device=obj_pcd.device)
        )
    
    indices = knn_result[0].unsqueeze(0)
    
    obj_pcd_grouping = pointops.grouping2(obj_pcd[0].contiguous(), indices.int())
    obj_nor_grouping = pointops.grouping2(obj_nor[0].contiguous(), indices.int())
    # obj_con_point_dist = (obj_pcd_grouping - dis_points).sum(dim=2).abs()
    obj_con_point_dist = ((obj_pcd_grouping - dis_points) * obj_nor_grouping).sum(dim=2).abs()
    # obj_con_point_dist = torch.linalg.norm(obj_pcd_grouping - dis_points, dim=2)
    thres_mask = obj_con_point_dist < thres_dis
    # maybe look if these are inside of object

    # t = Delaunay(obj_pcd.cpu().detach().numpy()[0])
    # hull_mask = torch.from_numpy(t.find_simplex(dis_points.cpu().detach().numpy()[0])>=0).to(device='cuda').unsqueeze(dim=0)

    mask = thres_mask

    SPF_loss = obj_con_point_dist[mask].mean()
    return SPF_loss

def SRF_loss(points): # calculates loss for links too far gone (in the possible limits)
    B, *points_shape = points.shape
    dis_spen = (points.unsqueeze(1) - points.unsqueeze(2) + 1e-13).square().sum(3).sqrt()
    dis_spen = torch.where(dis_spen < 1e-6, 1e6 * torch.ones_like(dis_spen), dis_spen)
    dis_spen = 0.02 - dis_spen
    dis_spen[dis_spen < 0] = 0
    SPF_loss = dis_spen.sum() / B
    # SPF_loss = dis_spen.mean()
    return SPF_loss

@dataclass
class TrainParams:
    batch_size: int = 128
    num_workers: int = 0
    epochs: int = 3000
    lr: float = 1e-4
    data_path: str = "datasets/Realdex/Realdex"

@dataclass
class HandParams:

    ddpm_params: Optional[DDPMParams] = None
    unet_params: Optional[UNetParams] = None
    grasp_with_object_params: Optional[GraspWithObjectParams] = None
    train_params: Optional[TrainParams] = None

    device: str = 'cpu'

    normalize: bool = True
    normalize_x: bool = True
    normalize_x_trans: bool = True
    num_points: int = None
    use_normal: bool = True
    data_path: Path = "datasets/Realdex/Realdex"
    pcds_nors_pattern: str = "object_pcds_nors.pkl"
    data_pattern: str = "realdex_shadowhand_downsample.pt"
    hand_limit_path: str = ""

    urdf_assets_file: Path = "assets/sr_description/mujoco_models/urdfs/shadowhand_motor_plus.urdf"

    @classmethod
    def from_dict(cls, params: dict):

        params['hand_limit_path']

        return cls

    @classmethod
    def from_yaml(cls, path: Path, device = "cuda:0"):

        params = yaml.load(path.open('rb'), yaml.Loader)
        
        instance = cls(
            **params['params'],
            device=device
        )

        if 'DDPM' in params:
            instance.ddpm_params = DDPMParams(**params['DDPM'])
        if 'UNetModel' in params:
            instance.unet_params = UNetParams(**params['UNetModel'])
        if 'GraspWithObject' in params:
            instance.grasp_with_object_params = GraspWithObjectParams(**params['GraspWithObject'])
        if 'train' in params:
            instance.train_params = TrainParams(**params['train'])

        return instance

class Limits:
    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = upper

    def as_tensor(self, device = 'cpu'):
        return Limits(
            torch.tensor(self.lower, device=device) if not torch.is_tensor(self.lower) else self.lower.to(device),
            torch.tensor(self.upper, device=device) if not torch.is_tensor(self.upper) else self.upper.to(device)
            )

class HandMetadata:

    def __init__(self, params: HandParams):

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
        self.batch_size = params.train_params.batch_size if not params.train_params is None else 1

        hand_limits = yaml.load(Path(params.hand_limit_path).open('rb'), yaml.Loader)
        # np.array([hand_limits["joint_min_value"], hand_limits["joint_max_value"]])
        

        self.joint_names = hand_limits["joint_names"]

        self.old_joint_limits = Limits( 
            np.array(hand_limits["joint_min_value"], dtype=np.float32), 
            np.array(hand_limits["joint_max_value"], dtype=np.float32)
        )

        # self.global_lower = np.array(hand_limits["global_lower"])
        # self.global_upper = np.array(hand_limits["global_upper"])

        self.translate_limits = Limits(
            np.array(hand_limits["global_lower"], dtype=np.float32),
            np.array(hand_limits["global_upper"], dtype=np.float32)
        )

        self.urdf_assets_file = params.urdf_assets_file
        self.robot = pk.build_chain_from_urdf(open(params.urdf_assets_file).read()).to(dtype=torch.float, device=self.device)
        # self.robot_full = URDF_PARSER.URDF.from_xml_file(params.urdf_assets_file)

        self.collision_points = {}
        self.visual_points = {}
        self.visual_normals = {}
        urdf_info = URDF.from_xml_string(open(params.urdf_assets_file).read())

        self.joint_names_ = []
        joint_lower = []
        joint_upper = []

        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

        for joint_name, joint_info in urdf_info.joint_map.items():

            if not joint_info.type == 'revolute':
                continue

            self.joint_names_.append(joint_name)
            joint_lower.append(joint_info.limit.lower)
            joint_upper.append(joint_info.limit.upper)

        self.joint_limits = Limits( 
            np.array(joint_lower, dtype=np.float32), 
            np.array(joint_upper, dtype=np.float32)
        )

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
                params.device, dtype=torch.float32).unsqueeze(0).repeat(self.batch_size, 1, 1)
            # self.visual_normals[link.name] = torch.from_numpy(vis_pcd.normals).to(
            #     params.device, dtype=torch.float32).unsqueeze(0).repeat(self.batch_size, 1, 1)
            
            col_mesh = o3d.geometry.TriangleMesh()

            for col in link.collisions:
                geom = load_geom[type(col.geometry)](col)

                col_mesh += geom

            col_pcd = col_mesh.sample_points_uniformly(number_of_points=int(len(col_mesh.vertices)*0.5), use_triangle_normal=True)

            col_pts = np.asarray(col_pcd.points)

            self.collision_points[link.name] = torch.from_numpy(col_pts).to(
                params.device, dtype=torch.float32).unsqueeze(0).repeat(self.batch_size, 1, 1)

    @property
    def limits(self) -> np.ndarray: # try to turn to torch 
        return self.translate_limits, self.joint_limits

    def reset_kinematics(self):
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None
        self.robot = pk.build_chain_from_urdf(open(self.urdf_assets_file).read()).to(dtype=torch.float, device=self.device)

    def update_kinematics(self, trans_joints):
        # global_translation = q[:,:3]
        # global_rotation = q[:,:3] could implement like this
        # global_joints = q[:, -24:]

        if trans_joints.shape[1] == 3+24:
            self.global_translation = trans_joints[:, :3]
            self.global_rotation = torch.tensor(np.identity(3)).view(1,3,3).repeat(trans_joints.shape[0],1,1).to(device=self.device, dtype=torch.float32)
            self.current_status = self.robot.forward_kinematics(trans_joints[:, 3:])

        else:# 3+4+24
            self.global_translation = trans_joints[:, :3]
            self.global_rotation = torch.tensor(Rotation.from_quat(as_numpy(trans_joints[:, 3:-24])).as_matrix()).to(device=self.device, dtype=torch.float32)
            self.current_status = self.robot.forward_kinematics(trans_joints[:, -24:])
    
    def get_keypoints(self, q=None):
        if q is not None:
            self.update_kinematics(q)
        
        keypoints = [self.current_status[link_name].get_matrix()[0,:3,3:].T.expand(self.batch_size, -1, -1) for link_name in self.current_status]
        keypoints = torch.cat(keypoints, dim=1)
        keypoints = torch.bmm(keypoints, self.global_rotation.transpose(1, 2)) + self.global_translation.unsqueeze(1)
        return keypoints
    
    def get_dis_keypoints(self, q=None, exluded_links = ['rh_forearm', 'rh_wrist', 'rh_palm']):
        if q is not None:
            self.update_kinematics(q)

        collision_points = []

        for link_name in self.collision_points:
            if len(self.collision_points[link_name]) == 0 and link_name in exluded_links:
                continue
            collision_points.append(self.current_status[link_name].transform_points(self.collision_points[link_name]).expand(self.batch_size, -1, -1))

        collision_points = torch.cat(collision_points, dim=1)
        collision_points = torch.bmm(collision_points, self.global_rotation.transpose(1, 2)) + self.global_translation.unsqueeze(1)
        
        return collision_points
    
    def get_surface_points(self, q=None, exluded_links = ['rh_forearm', 'rh_wrist']):
        if q is not None:
            self.update_kinematics(q)
        visual_points = []
        vis_pts = []

        for link_name in self.visual_points:
            if link_name in exluded_links:
                continue
            # trans_matrix = self.current_status[link_name].get_matrix()
            # vis_ = torch.cat([self.visual_points[link_name], torch.ones((self.visual_points[link_name].shape[0], self.visual_points[link_name].shape[1], 1)).to(self.device)], axis=2)
            # visual_points.append(
            #     torch.matmul(trans_matrix, vis_.transpose(1, 2)).transpose(1, 2)[..., :3])

            visual_points.append(self.current_status[link_name].transform_points(self.visual_points[link_name]))

        visual_points = torch.cat(visual_points, 1)
        # vis_pts = torch.cat(vis_pts, 1)
        visual_points = torch.matmul(
            self.global_rotation.float(), 
            visual_points.transpose(1, 2)
            ).transpose(1,2) + self.global_translation.unsqueeze(1)
        
        return visual_points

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

        mesh = self.shape_create[type(geometry.geometry)](geometry)

        mesh.compute_triangle_normals()

        mesh.translate(translation, relative=False)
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
