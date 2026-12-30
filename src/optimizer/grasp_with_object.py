from typing import Dict
import os
import numpy as np
import torch
import pickle
import torch.functional as F
from dataclasses import dataclass
from typing import Optional, Literal

from utils.layout import GraspWithObjectParams
# from utils.handmodel import get_handmodel, ERF_loss, SPF_loss, SRF_loss
# from datasets.dataloader import normalize, denormalize
from utils.utils import denormalize, ERF_loss, SPF_loss, SRF_loss

# @dataclass
# class GraspWithObjectParams:
#     guidance_scale: float = 1
#     grad_scale: float = 0.2
#     # clip_grad_by_value: dict = {"min": -0.1, "max": 0.1}
#     clip_grad_by_min: float = -0.1
#     clip_grad_by_max: float = 0.1
#     SRF_loss: float = 1.5
#     SPF_loss: float = 1.4
#     ERF_loss: float = 0.4

class Optimizer():

    def __init__(self) -> None:
        pass

    def gradient(self) -> torch.Tensor:
        pass

class GraspWithObject(Optimizer):
    _NORMALIZE_LOWER = -1.
    _NORMALIZE_UPPER = 1.
    def __init__(self, params, metadata, device, slurm: bool = False, *args, **kwargs) -> None:
        self.device = device

        self.params = params.grasp_with_object_params
        self.metadata = metadata
        # self.hand_params = HandParams(device=self.device)

        self._BATCH_SIZE = 1
        # self.scale = params['grad_scale']
        # self.clip_grad_by_value = params['clip_grad_by_value']
        # self.modeling_keys = params['modeling_keys']
        # self.normalize_x = params['normalize_x']
        # self.normalize_x_trans = params['normalize_x_trans']

        self.normalize = params.normalize

        # self.asset_dir = params['asset_dir_slurm'] if slurm else params['asset_dir']
        
        # self.hand_model = get_handmodel(params['urdf_assets_file'], batch_size=self._BATCH_SIZE, device=self.device)
        # self.guidance_scale = params['guidance_scale']
        # self.weight_ERF_loss = params['loss_weights']['ERF_loss']
        # self.weight_SPF_loss = params['loss_weights']['SPF_loss']
        # self.weight_SRF_loss = params['loss_weights']['SRF_loss']

        print(f"\033[1;33m[INFO] ERF weight: {self.params.ERF_loss}\033[0m")
        print(f"\033[1;33m[INFO] SPF weight: {self.params.SPF_loss}\033[0m")
        print(f"\033[1;33m[INFO] SRF weight: {self.params.SRF_loss}\033[0m")
        print("\033[1;33m[INFO] Modifying ERF and SPF weights can effectively control the generated results you desire.\033[0m")

    def optimize(self, x: torch.Tensor, data: Dict, t: int) -> torch.Tensor:
        """ Compute gradient for optimizer constraint

        Args:
            x: the denosied signal at current step, which is detached and is required grad
            data: data dict that provides original data
            t: sample time

        Return:
            The optimizer objective value of current step
        """
        obj_pcd = data['pos'].to(self.device)

        # self.metadata.reset_kinematics()

        self.metadata.update_kinematics(x)
        hand_pts = self.metadata.get_surface_points(x).to(dtype=torch.float32)

        # self.hand_model.update_kinematics(q = x)
        # hand_pcd = self.hand_model.get_surface_points(q= x).to(dtype=torch.float32)

        normal = data['normal'].clone().detach().requires_grad_(True).to(self.device)
        obj_pcd = torch.func.rearrange(obj_pcd, '(b n) c -> b n c', b=self._BATCH_SIZE, n=normal.shape[1])

        obj_pcd_nor = torch.cat((obj_pcd, normal), dim=-1).to(dtype=torch.float32)
        ERF_loss_value = ERF_loss(obj_pcd_nor, hand_pts)
        dis_keypoint = self.metadata.get_dis_keypoints(x)
        # dis_keypoint = self.hand_model.get_dis_keypoints(q= x)
        SPF_loss_value = SPF_loss(dis_keypoint, obj_pcd_nor)
        hand_keypoint = self.metadata.get_keypoints(x)
        # hand_keypoint = self.hand_model.get_keypoints(q= x)
        SRF_loss_value = SRF_loss(hand_keypoint)
        # return  self.weight_SPF_loss * SPF_loss_value + self.weight_ERF_loss * ERF_loss_value
        return  self.params.SRF_loss * SRF_loss_value  + self.params.SPF_loss * SPF_loss_value + self.params.ERF_loss * ERF_loss_value
    
    def gradient(self, x: torch.Tensor = None, x_0: torch.Tensor= None, data: Dict= None, x_mean: torch.Tensor= None, x_sample: torch.Tensor= None, std = None) -> torch.Tensor:
        """ 
        Compute gradient for optimizer constraint and update the state based on the current gradient.

        Args:
            x: The denoised signal at the current step, used to compute the gradient (default: None).
            x_0: The predicted ground truth signal (default: None), used as a reference for computing the objective.
            data: A data dictionary that provides the original input data and other relevant information :normal (default: None).
            x_mean: The mean of the predicted signal, used for correction in the mixing step (optional, default: None).
            x_sample: The sampled noisy signal at the current step 
            std: The standard deviation (noise scale) used to guide the gradient update (default: None).

        Returns:
            torch.Tensor: The updated signal after applying the computed gradient and correction step.

        Raises:
            AssertionError: If neither `x`, `x_0`, `data`, `x_sample` are provided.

        Process Overview:
            1. The function asserts that at least one of the required tensors (`x`, `x_0`, `data`, or `x_sample`) is provided.
            2. It initializes the gradients for each batch and computes an optimization objective based on `x_0`.
            3. The objective is normalized, and the gradient of the objective is computed with respect to `x`.
            4. The gradient is scaled and adjusted based on a guidance rate and noise scale, and a direction mix is computed.
            5. The function computes the final step to update the state (`x_t`), either based on `x_mean` or `x_sample`.
        
        Detailed Steps:
            - A batch-wise gradient computation is performed by splitting `x_0` into chunks of size `self._BATCH_SIZE`.
            - The signal is optionally denormalized (for translations and angles) before computing the objective.
            - The gradient is scaled using `self.scale` and optionally clipped.
            - A mixing step is applied between the computed gradient direction (`d_star`) and the difference from the mean or sample (`d_sample`).
            - The updated signal is returned, which will be used for further iterations of the optimization.
        """
        assert (x_sample !=None and x != None and x_0 != None and data != None and x.shape[0] == self._BATCH_SIZE), 'x, x_0, data, x_sample must be provided and x.shape[0] == self._BATCH_SIZE'
        _, *x_shape= x.shape
        eps = 1e-8
        with torch.enable_grad():
            # concatenate the id rot to x_in
            grad_list = []
            for i in range(x.shape[0] // self._BATCH_SIZE):
                i_x_0_in =x_0[i*self._BATCH_SIZE:(i+1)*self._BATCH_SIZE, :].requires_grad_(True)
                if self.normalize:
                    i_x_0_in_denorm_trans = denormalize(i_x_0_in[:, :3], self.metadata.translate_limits.as_tensor(i_x_0_in.device))
                else:
                    i_x_0_in_denorm_trans = i_x_0_in[:, :3]
                if self.normalize:
                    i_x_0_in_denorm_angle = denormalize(i_x_0_in[:, -24:], self.metadata.joint_limits.as_tensor(i_x_0_in.device))
                else:
                    i_x_0_in_denorm_angle = i_x_0_in[:, -24:]
                i_x_0_in_denorm = torch.cat([i_x_0_in_denorm_trans, i_x_0_in_denorm_angle], dim=-1)
                obj = self.optimize(i_x_0_in_denorm, data, t=i)
                ###TODO
                obj = torch.linalg.norm(obj)
                i_grad = torch.autograd.grad(obj, x, retain_graph=True, allow_unused=True)[0]
                grad_list.append(i_grad)
            grad = torch.cat(grad_list, dim=0)
            grad = grad
            gradient = torch.cat([grad[:, :3], grad[:, 3:]], dim=-1) 
            grad_norm = torch.linalg.norm(gradient, dim=1).view(-1, 1)
            if std.dim() == 1:
                std = std.unsqueeze(1)
            r = torch.sqrt(torch.tensor(*x_shape)) * std[0,0]
            guidance_rate = self.params.guidance_scale
            d_star = -r * gradient/ (grad_norm + eps)
            if x_mean !=None:
                d_sample = x_sample -x_mean
            else:
                d_sample = std*torch.randn_like(data['x'], device=self.device)###dpm_solver++
            mix_direction = d_sample + guidance_rate * (d_star - d_sample)
            mix_direction_norm = torch.linalg.norm(mix_direction, dim= 1).view(-1, 1)
            mix_step = mix_direction / (mix_direction_norm + eps) * r
            if x_mean !=None:
                x_t =  x_mean + mix_step
            else:
                x_t =  x_sample + mix_step
            return x_t
