import numpy as np
import pyquaternion as pq
from typing import List
import open3d as o3d

dX = np.array([1.,0.,0.])
dY = np.array([0.,1.,0.])
dZ = np.array([0.,0.,1.])

EPS = np.finfo(np.float32).eps

def transform_marker(scale = 0.3):
    points = []
    colors = []
    for direction in range(3):
        for i in range(10):
            point = np.zeros(3, dtype=np.float32)
            color = np.zeros(3, dtype=np.float32)
            point[direction] = i * scale * 0.1
            color[direction] = 1.0
            points.append(point)
            colors.append(color)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.stack(points, axis=0))
    cloud.colors = o3d.utility.Vector3dVector(np.stack(colors, axis=0))
    return cloud

def q_to_R(qs: np.ndarray, order = "ROS") -> np.ndarray:
    '''
    Batch conversion of quaternions to rotation matrices.
    Replace the quaternion dimension with the two rotation matrix dimensions
    @params:
    - qs: np.ndarray -- a single quaternion or multi-dimensional array with quaternions as the last dimension
    - order: {"ROS", "classic"} -- "xyzw" or "wxyz"
    '''

    qs = qs.astype(np.float128)
    if len(qs.shape) < 2:
        np.expand_dims(qs, 0)

    assert qs.shape[-1] == 4

    if order == "ROS":
        qs = np.roll(qs, 1, -1)
    
    old_shape = qs.shape[:-1]

    R11 = 2 * ( qs[...,0] ** 2 + qs[...,1] ** 2 ) - 1
    R21 = 2 * ( qs[...,1] * qs[...,2] + qs[...,0]*qs[...,3] )
    R31 = 2 * ( qs[...,1] * qs[...,3] - qs[...,0]*qs[...,2] )

    R12 = 2 * ( qs[...,1] * qs[...,2] - qs[...,0]*qs[...,3] )
    R22 = 2 * ( qs[...,0] ** 2 + qs[...,2] ** 2 ) - 1
    R32 = 2 * ( qs[...,2] * qs[...,3] + qs[...,0]*qs[...,1] )

    R13 = 2 * ( qs[...,1] * qs[...,3] + qs[...,0]*qs[...,2] )
    R23 = 2 * ( qs[...,2] * qs[...,3] - qs[...,0]*qs[...,1] )
    R33 = 2 * ( qs[...,0] ** 2 + qs[...,3] ** 2 ) - 1

    Rx1 = np.stack([R11, R21, R31], axis=-1)
    Rx2 = np.stack([R12, R22, R32], axis=-1)
    Rx3 = np.stack([R13, R23, R33], axis=-1)

    # return np.stack([Rx1, Rx2, Rx3], axis=-1).reshape(old_shape + (3,3)).astype(np.float64)
    return np.stack([Rx1, Rx2, Rx3], axis=-1).reshape(old_shape + (3,3))

def apply_many(transform, vecs, dim=3):
    return np.moveaxis(np.tensordot(transform, vecs[...,:dim], [[1],[-1]]), 0, -1)

def apply_many_hom(transform, vecs, dim=3):
    R = transform[:dim,:dim]
    t = transform[:dim,dim]
    return apply_many(R, vecs, dim) + t

def dh(points):
    return points[...,:2] / (points[...,2:3] + EPS)

def h(points, dpt=None):
    z = np.ones_like(points[...,:1])
    hpx = np.concatenate([points,z], axis=-1)
    if dpt is None:
        dpt = 1.0
    return hpx * dpt

def rodrigues_r_R(r, theta):
    kx, ky, kz = r
    K = np.array([
        [0, -kz, ky],
        [kz, 0, -kx],
        [-ky, kx, 0]
    ])
    return np.identity(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def R_to_q(R):
    return pq.Quaternion._from_matrix(R, atol=1e-6).elements

def deg_to_rad(*args):
    rads = []
    for arg in args:
        rads.append(arg * np.pi / 180)
    return rads

def rad_to_deg(*args):
    degs = []
    for arg in args:
        degs.append(arg * 180 / np.pi)
    return degs

class Transform():

    def __init__(self, pose):
        self._pose = pose
    
    @classmethod
    def id(cls):
        pose = np.array([
            [1,0,0,0],
            [0,1,0,0],
            [0,0,1,0],
            [0,0,0,1],
        ], dtype = np.float32)
        return cls(pose)
    
    def apply(self, vectors):
        if vectors.shape[-1] == 3:
            _vectors = np.concatenate([vectors, np.ones_like(vectors[...,0:1])], axis=-1)
        _vectors = np.tensordot(self._pose, _vectors, axes=[[-1],[-1]]).transpose(1,2,0)
        if vectors.shape[-1] == 3:
            _vectors = _vectors[...,:-1]
        return _vectors

    @classmethod
    def from_Rxyx(self, rx1, ry, rx2):
        X_1 = Transform.from_axis_angle(dX, rx1)
        Y = Transform.from_axis_angle(dY, ry)
        X_2 = Transform.from_axis_angle(dX, rx2)
        return X_1 @ Y @ X_2

    @classmethod
    def from_t(cls, t):
        T = cls.id()
        T._pose[:3,3] = t
        return Transform(T._pose)

    @classmethod
    def from_axis_angle(cls, axis, angle):
        T = cls.id()
        R = rodrigues_r_R(axis, angle)
        T._pose[:3,:3] = R
        return Transform(T._pose)

    @classmethod
    def from_t_r(cls, t, r):
        frame = cls.id()
        frame._pose[:3,3] = t
        frame._pose[:3,:3] = r
        return frame
    
    @classmethod
    def from_t_q(cls, t, q):
        rotmat = pq.Quaternion(q).rotation_matrix
        return cls.from_t_r(t, rotmat)

    def o3d_marker(self, scale=0.3):
        cloud = transform_marker(scale)
        cloud.transform(self._pose)
        return cloud

    def R_to_XYX(self):
        y = np.arccos(self._pose[0,0])

    def __repr__(self):
        return f"TRANSFORM\nTranslation:\n{self.t()}\nRotation:\n{self.r()}"

    def __matmul__(self, other):
        return Transform(self._pose @ other._pose)

    def t(self):
        return self._pose[:3,3].T

    def r(self):
        return self._pose[:3,:3]
    
    def inv(self):
        return Transform(np.linalg.inv(self._pose))

    def quiver(self):
        X,Y,Z = np.stack(3*[self.t()]).T
        U,V,W = self.r()
        return X,Y,Z,U,V,W

    def draw_on_ax(self, ax, scale=0.1, c_i=0, lw=5, text=None):
        colors = ["red", "green", "blue", "grey", "orange", "purple"]*5
        x,y,z,u,v,w = self.quiver()
        if not text is None:
            ax.text(x[0]+scale/6,y[0]+scale/6,z[0]+scale/6, text, fontsize="medium")
        return ax.quiver(x,y,z,u,v,w, length=scale, color=["red", "green", "blue"]+6*[colors[c_i]], linewidths=lw)

    def numpy(self):
        return self._pose
    
def array_to_transforms(ts: np.ndarray, qs: np.ndarray) -> List[Transform]:
    
    out = []

    Rs = q_to_R(qs)

    for t, R in zip(ts, Rs):
        out.append(Transform.from_t_r(t,R))
    
    return out