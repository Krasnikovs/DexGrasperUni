import torch
from pathlib import Path

from models.ddpm import DDPM
from models.unet import UNetModel
from optimizer.grasp_with_object import GraspWithObject

def load_model(params, metadata, weight_path = None, load_weight: bool = False, set_optimizer: bool = False):
    unet_model = UNetModel(params.unet_params, device=params.device).to(params.device)
    model = DDPM(unet_model, False, params=params.ddpm_params, metadata=metadata, device=params.device).to(params.device)

    if set_optimizer:
        optim = GraspWithObject(params, metadata, device=params.device)
        model.set_optimizer(optim)
    
    if weight_path is not None:
        state_dict = torch.load(weight_path)
        model.load_state_dict(state_dict)

    return model

def save_model(model, path):

    if not isinstance(path, Path):
        Path(path)
    torch.save(model.state_dict(), path)
