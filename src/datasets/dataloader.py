import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import yaml
from scipy.spatial.transform import Rotation
from pathlib import Path
import os
import pickle

# from utils.utils import HandParams
from utils.grasp_dataframe import ShadowhandGrasp

def normalize(a, limits):
    return ((a - limits.lower) / (limits.upper - limits.lower + np.finfo(float).eps)) * 2 - 1

def denormalize(a, limits):
    return ((a + 1) / 2) * (limits.upper - limits.lower + np.finfo(float).eps) + limits.lower

def trans_normalize(self, global_trans: torch.Tensor):
    global_trans_norm = torch.div((global_trans - self._global_trans_lower), (self._global_trans_upper - self._global_trans_lower))
    global_trans_norm = global_trans_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    return global_trans_norm

def trans_denormalize(self, global_trans: torch.Tensor):
    global_trans_denorm = global_trans + (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    global_trans_denorm /= (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER)
    global_trans_denorm = global_trans_denorm * (self._global_trans_upper - self._global_trans_lower) + self._global_trans_lower
    return global_trans_denorm

def angle_normalize(joint_angle: torch.Tensor):
    joint_angle_norm = torch.div((joint_angle - self._joint_angle_lower), (self._joint_angle_upper - self._joint_angle_lower))
    joint_angle_norm = joint_angle_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    return joint_angle_norm

def angle_denormalize(self, joint_angle: torch.Tensor):
    joint_angle_denorm = joint_angle + (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2
    joint_angle_denorm /= (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER)
    joint_angle_denorm = joint_angle_denorm * (self._joint_angle_upper - self._joint_angle_lower) + self._joint_angle_lower
    return joint_angle_denorm

class GraspDataset(Dataset):

    def __init__(self, grasps, object_pcds, params, metadata) -> None:
        super(GraspDataset, self).__init__()

        self.params = params
        self.metadata = metadata
        # self.hand_params = HandParams(device='cpu')

        self.grasps = grasps
        self.object_pcds = object_pcds

    def __len__(self):
        return len(self.grasps)
    
    def __getitem__(self, index):

        grasp = self.grasps[index]

        # hand_translate_and_joints = torch.cat([
        #     self.hand_params.trans_normalize(torch.tensor(grasp.translation)), 
        #     self.hand_params.angle_normalize(torch.tensor(grasp.joint_values))
        #     ],dim=0).requires_grad_(True)

        p = [i.replace('rh_', '') for i in self.params.joint_names]
        idn_ph = [p.index(item) for i, item in enumerate(grasp._joint_names)]
        idn_hp = [grasp._joint_names.index(item) for i, item in enumerate(p)]
        # hand_values = np.concat([grasp.translation, grasp.joint_values[idn_hp]])

        # normalized_hand_values = torch.tensor(normalize(hand_values, self.params.limits).astype(np.float32))
        # [p.index(item) for i, item in enumerate(h)]

        # normalized_hand_values[3:] = normalized_hand_values[3:][idn_ph]

        trans_limits, joint_limits = self.metadata.limits

        normalized_trans_values = torch.tensor(normalize(grasp.translation, trans_limits))
        normalized_joint_values = torch.tensor(normalize(grasp.joint_values[idn_hp], joint_limits)[idn_ph])

        normalized_hand_values = torch.cat([normalized_trans_values, normalized_joint_values]).to(torch.float32)

        object_pcd = self.object_pcds[grasp.item_name]
        rotated_points = np.einsum('mn, kn->km', grasp.rotation.T, object_pcd[:,:3])
        rotated_normals = np.einsum('mn, kn->km', grasp.rotation.T, object_pcd[:,3:])

        rand = np.random.permutation(len(object_pcd))

        data = {
            'x': normalized_hand_values.requires_grad_(True),
            'pos': rotated_points[rand[:self.params.num_points]], 
            'scene_rot_mat': grasp.rotation.T,
            'scene_id': grasp.item_name,
            'normal': rotated_normals[rand[:self.params.num_points]],
        }

        feat = np.concatenate([rotated_normals], axis=-1)
        data['feat'] = torch.tensor(feat)

        for key in data:
            if not torch.is_tensor(data[key]) and type(data[key]) is not str:
                data[key] = torch.tensor(data[key])
        
        return data

    @classmethod
    def load(cls, params, metadata):
        path = Path(params.data_path)

        object_pcds = pickle.load(path.joinpath(params.pcds_nors_pattern).open('rb'))
        grasp_data = torch.load(path.joinpath(params.data_pattern), weights_only=False)
        
        grasps = []
        for grasp in grasp_data['metadata']:
            grasps.append(ShadowhandGrasp.from_dict(grasp))

        return cls(grasps, object_pcds, params, metadata)


class GraspTestDataset(Dataset):

    def __init__(self, grasps, object_pcds, hand_params) -> None:
        super(GraspDataset, self).__init__()

        self.hand_params = hand_params

        self.grasps = grasps
        self.object_pcds = object_pcds

    def __len__(self):
        return len(self.grasps)
    
    def __getitem__(self, index):

        grasp = self.grasps[index]

        hand_translate_and_joints = torch.cat([
            self.hand_params.trans_normalize(torch.tensor(grasp.translation)), 
            self.hand_params.angle_normalize(torch.tensor(grasp.joint_values))
            ]).requires_grad_(True)

        hand_values = torch.cat([grasp.translation, grasp.joint_values],dim=0).requires_grad_(True)

        normalized_hand_values = normalize(hand_values, self.hand_params.limits)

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

    def normalize(self):
        global_trans_norm = torch.div((global_trans - self._global_trans_lower), (self._global_trans_upper - self._global_trans_lower))
        global_trans_norm = global_trans_norm * (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) - (self._NORMALIZE_UPPER - self._NORMALIZE_LOWER) / 2

    @classmethod
    def load(cls, params: dict[str, any]):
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
