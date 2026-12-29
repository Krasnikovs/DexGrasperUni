from dataclasses import dataclass, field
from typing import Literal
from copy import copy

@dataclass
class DDPMParams:
    steps: int = 100
    beta: list[int] = field(default_factory=lambda: copy([0.0001, 0.01]))
    beta_schedule: Literal['linear'] = 'linear'
    s: float = 0.008
    opt_interval: int = 1
    rand_t_type: Literal['half'] = 'half'
    loss_type: Literal['l1'] = 'l1'

@dataclass
class UNetParams:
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

@dataclass
class GraspWithObjectParams:
    guidance_scale: float = 1
    grad_scale: float = 0.2
    # clip_grad_by_value: dict = {"min": -0.1, "max": 0.1}
    clip_grad_by_min: float = -0.1
    clip_grad_by_max: float = 0.1
    SRF_loss: float = 1.5
    SPF_loss: float = 1.4
    ERF_loss: float = 0.4

@dataclass
class TrainParams:
    batch_size: int = 128
    num_workers: int = 0
    epochs: int = 3000
    lr: float = 1e-4
    data_path: str = "datasets/Realdex/Realdex"