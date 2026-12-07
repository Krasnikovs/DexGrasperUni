import torch
import numpy as np
from typing import Callable, Optional, Literal, Tuple, Sequence

class ShadowhandGrasp:

    _joint_names = ['WRJ2', 'WRJ1', 'FFJ4', 'FFJ3', 'FFJ2', 'FFJ1', 
                    'MFJ4', 'MFJ3', 'MFJ2', 'MFJ1', 
                    'RFJ4', 'RFJ3', 'RFJ2', 'RFJ1', 
                    'LFJ5', 'LFJ4', 'LFJ3', 'LFJ2', 'LFJ1', 
                    'THJ5', 'THJ4', 'THJ3', 'THJ2', 'THJ1']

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