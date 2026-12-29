import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import yaml
from scipy.spatial.transform import Rotation
from pathlib import Path
import os
import pickle

from utils.grasp_dataframe import ShadowhandGrasp
from utils.utils import normalize

# def normalize(a, limits):
#     return ((a - limits.lower) / (limits.upper - limits.lower + np.finfo(float).eps)) * 2 - 1

# def denormalize(a, limits):
#     return ((a + 1) / 2) * (limits.upper - limits.lower + np.finfo(float).eps) + limits.lower

class GraspDataset(Dataset):

    def __init__(self, grasps, object_pcds, params, metadata) -> None:
        super(GraspDataset, self).__init__()

        self.params = params
        self.metadata = metadata

        self.grasps = grasps
        self.object_pcds = object_pcds

    def __len__(self):
        return len(self.grasps)
    
    def __getitem__(self, index):

        grasp = self.grasps[index]

        # p = [i.replace('rh_', '') for i in self.metadata.joint_names]
        # idn_ph = [p.index(item) for i, item in enumerate(grasp._joint_names)]
        # idn_hp = [grasp._joint_names.index(item) for i, item in enumerate(p)]

        if self.params.normalize:
            trans_limits, joint_limits = self.metadata.limits

            normalized_trans_values = torch.tensor(normalize(grasp.translation, trans_limits))
            normalized_joint_values = torch.tensor(normalize(grasp.joint_values, joint_limits))
        else:
            normalized_trans_values = grasp.translation
            normalized_joint_values = grasp.joint_values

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
            if torch.is_tensor(data[key]):
                data[key] = data[key].to(self.params.device)
        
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
