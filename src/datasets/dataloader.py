import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import yaml
from scipy.spatial.transform import Rotation
from pathlib import Path
import os
import pickle

from utils.utils import HandParams
from utils.grasp_dataframe import ShadowhandGrasp

class GraspDataset(Dataset):

    _joint_names = ['WRJ2', 'WRJ1', 'FFJ4', 'FFJ3', 'FFJ2', 'FFJ1', 
                    'MFJ4', 'MFJ3', 'MFJ2', 'MFJ1', 
                    'RFJ4', 'RFJ3', 'RFJ2', 'RFJ1', 
                    'LFJ5', 'LFJ4', 'LFJ3', 'LFJ2', 'LFJ1', 
                    'THJ5', 'THJ4', 'THJ3', 'THJ2', 'THJ1']
    # _joint_angle_lower = torch.tensor([-0.5235988, -0.7853982, -0.43633232, 0., 0., 0., -0.43633232, 0., 0., 0.,
    #                                    -0.43633232, 0., 0., 0., 0., -0.43633232, 0., 0., 0., -1.047, 0., -0.2618,
    #                                    -0.5237, 0.])
    # _joint_angle_upper = torch.tensor([0.17453292, 0.61086524, 0.43633232, 1.5707964, 1.5707964, 1.5707964, 0.43633232,
    #                                    1.5707964, 1.5707964, 1.5707964, 0.43633232, 1.5707964, 1.5707964, 1.5707964,
    #                                    0.6981317, 0.43633232, 1.5707964,  1.5707964, 1.5707964, 1.047, 1.309, 0.2618,
    #                                    0.5237, 1.])

    # _global_trans_lower = torch.tensor([-0.13128923, -0.10665303, -0.45753425])
    # _global_trans_upper = torch.tensor([0.12772022, 0.22954416, -0.21764427])


    # _NORMALIZE_LOWER = -1.
    # _NORMALIZE_UPPER = 1.

    def __init__(self, grasps, object_pcds) -> None:
        super(GraspDataset, self).__init__()

        self.hand_params = HandParams()

        self.grasps = grasps
        self.object_pcds = object_pcds

        # self.len = len(dataset['metadata'])

        # self.hand_poses = [data['translations'] for data in dataset['metadata']]
        # self.joint_values = [data['joint_positions'] for data in dataset['metadata']]
        # self.hand_rotations = [data['rotations'] for data in dataset['metadata']]
        # self.item_names = [data['object_name'] for data in dataset['metadata']]

        # self.hand_poses = torch.tensor(self.hand_poses)
        # self.joint_values = torch.tensor(self.joint_values)
        # self.hand_rotations = torch.tensor(self.hand_rotations)

        # grasp_config_filename = 'data/dex_hand_limits.yaml'
        # with open(grasp_config_filename, encoding="utf-8") as grasp_config_file:
        #     joint_limit_yaml = yaml.load(grasp_config_file, Loader=yaml.FullLoader)

        # self.joint_name_order_ = joint_limit_yaml['joint_names']
        # joint_min_values = dict(zip(joint_limit_yaml['joint_names'], joint_limit_yaml['urdf_joint_values']['joint_min_value']))
        # joint_max_values = dict(zip(joint_limit_yaml['joint_names'], joint_limit_yaml['urdf_joint_values']['joint_max_value']))

        # self._joint_angle_lower = torch.tensor([joint_min_values[f'rh_{joint}'] for joint in self._joint_names])
        # self._joint_angle_upper = torch.tensor([joint_max_values[f'rh_{joint}'] for joint in self._joint_names])

        # self._global_trans_lower = torch.tensor(joint_limit_yaml['global_lower'])
        # self._global_trans_upper = torch.tensor(joint_limit_yaml['global_upper'])

        # self.object_nors = object_nors

    def __len__(self):
        return len(self.grasps)
    
    def __getitem__(self, index):

        # hand_translate = self.hand_poses[index]
        # joint_values = self.joint_values[index]
        # hand_rotation = self.hand_rotations[index].T

        # non_range = self.hand_params._joint_angle_lower > joint_values
        # if non_range.any():
        #     joint_values[non_range] = self.hand_params._joint_angle_lower[non_range]
        # non_range = self.hand_params._joint_angle_upper < joint_values
        # if non_range.any():
        #     joint_values[non_range] = self.hand_params._joint_angle_upper[non_range]
        

        # normalized_hand_translate = self.hand_params.trans_normalize(hand_translate)
        # normalized_joint_values = self.hand_params.angle_normalize(joint_values)
        # hand_translate_and_joints = torch.cat(
        #     [normalized_hand_translate, normalized_joint_values], 
        #     dim=0).requires_grad_(True) # why combine both?? figure out if why or can saprate?

        # item = self.item_names[index]
        # geo_v_and_v_norm = torch.tensor(self.object_nors[item])

        # # rand_rot = Rotation.random().as_matrix()

        # object_points_trans = np.einsum('mn, kn->km', hand_rotation, geo_v_and_v_norm[:,:3])
        # vertex_normal = np.einsum('mn, kn->km', hand_rotation, geo_v_and_v_norm[:,3:])

        # # object_points_trans = np.einsum('mn, kn->km', rand_rot, geo_v_and_v_norm[:,:3])
        # # vertex_normal = np.einsum('mn, kn->km', rand_rot, geo_v_and_v_norm[:,3:])

        # cam_tran = None

        # rand = np.random.permutation(len(object_points_trans))
        # vertex_normal = vertex_normal[rand[:2048]]
        # object_points_trans = object_points_trans[rand[:2048]]

        # # hand_point_and_joints = hand_point_and_joints.to(torch.float32)
        # # hand_rotation = torch.tensor(hand_rotation, dtype=torch.float64)
        # # nor = torch.tensor(nor, dtype=torch.float64)
        # # object_points_trans = torch.tensor(object_points_trans, dtype=torch.float64)

        # data = {
        #     'x': hand_translate_and_joints, # hand pose and joints
        #     'pos': object_points_trans, # objects ?? if nor is object mesh points this could be those points rotated???
        #     'scene_rot_mat': hand_rotation, # hand rotation
        #     # 'cam_tran': cam_tran, # camera pose, but empty?
        #     'scene_id': item, # object name
        #     'normal': vertex_normal, # ?? this could be an objects mesh points
        #     # 'offset': 1
        # }

        # feat = np.concatenate([vertex_normal], axis=-1)
        # data['feat'] = torch.tensor(feat)

        # for key in data:
        #     if not torch.is_tensor(data[key]) and type(data[key]) is not str:
        #         data[key] = torch.tensor(data[key])

        # return data

        grasp = self.grasps[index]

        hand_translate_and_joints = torch.cat([
            self.hand_params.trans_normalize(torch.tensor(grasp.translation)), 
            self.hand_params.angle_normalize(torch.tensor(grasp.joint_values))
            ],dim=0).requires_grad_(True)

        object_pcd = self.object_pcds[grasp.item_name]
        rotated_points = np.einsum('mn, kn->km', grasp.rotation.T, object_pcd[:,:3])
        rotated_normals = np.einsum('mn, kn->km', grasp.rotation.T, object_pcd[:,3:])

        rand = np.random.permutation(len(object_pcd))

        data = {
            'x': hand_translate_and_joints,
            'pos': rotated_points[rand[:2048]], 
            'scene_rot_mat': grasp.rotation.T,
            'scene_id': grasp.item_name,
            'normal': rotated_normals[rand[:2048]],
        }

        feat = np.concatenate([rotated_normals], axis=-1)
        data['feat'] = torch.tensor(feat)

        for key in data:
            if not torch.is_tensor(data[key]) and type(data[key]) is not str:
                data[key] = torch.tensor(data[key])
        
        return data

    @classmethod
    def load(cls, params: dict):
        path = Path(params['data_path'])

        if 'pcds_nors_pattern' in params:
            object_pcds = pickle.load(path.joinpath(params['pcds_nors_pattern']).open('rb'))
        else:
            object_pcds = pickle.load(path.joinpath('object_pcds_nors.pkl').open('rb'))
        
        if 'data_pattern' in params:
            grasp_data = torch.load(path.joinpath(params['data_pattern']), weights_only=False)
        else:
            grasp_data = torch.load(path.joinpath('realdex_shadowhand_downsample.pt'), weights_only=False)

        grasps = []
        for grasp in grasp_data['metadata']:
            grasps.append(ShadowhandGrasp.from_dict(grasp))

        return cls(grasps, object_pcds)
