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

    def __init__(self, grasps, object_pcds) -> None:
        super(GraspDataset, self).__init__()

        self.hand_params = HandParams()

        self.grasps = grasps
        self.object_pcds = object_pcds

    def __len__(self):
        return len(self.grasps)
    
    def __getitem__(self, index):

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
