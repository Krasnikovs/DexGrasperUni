import torch
import numpy as np
from typing import Callable, Optional, Literal, Tuple, Sequence

class ShadowhandGrasp:
    def __init__(self,
                translation: np.ndarray, 
                rotation: np.ndarray, 
                joint_values: np.ndarray,
                item_name: str,
                scale: float
            ):

        self.translation = translation
        self.rotation = rotation
        self.joint_values = joint_values
        self.item_name = item_name
        self.scale = scale

    @classmethod
    def from_dict(cls, d: dict[str, any]):
        trans = d['translations'].numpy()
        roat = d['rotations'].numpy()
        joints = d['joint_positions'].numpy()
        item = d['object_name']
        scale = d['scale']

        return cls(trans, roat, joints, item, scale)