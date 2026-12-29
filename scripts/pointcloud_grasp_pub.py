import torch
import numpy as np
import pickle
import os
from typing import Dict
from scipy.spatial.transform import Rotation
import open3d as o3d
import yaml
from pathlib import Path
import argparse
import threading

import rclpy
from rclpy.node import Node

from utils.utils import HandParams, HandMetadata, get_device, as_numpy
from utils.model import load_model
from utils.utils import normalize, denormalize
from utils.ros2 import JointStateSubscriber, PCDSubscriber, TFSubscriber, tf2_to_ndarray, pointcloud2_to_ndarray
from utils.ros2 import JointStatePublisher, TFPublisher, ndarray_to_tf2

# from ros2_subscribers import JointStateSubscriber, PCDSubscriber, TFSubscriber, tf2_to_ndarray, pointcloud2_to_ndarray
# from ros2_publishers import JointStatePublisher, TFPublisher, ndarray_to_tf2

def collate_fn_squeeze_pcd_batch(batch_data) -> Dict:
    """ General collate function used for dataloader.
    This collate function is used for point-transformer
    """
    offset, count = [], 0
    for item in batch_data['pos']:
        count += item.shape[0]
        offset.append(count)
    offset = torch.IntTensor(offset)
    batch_data['offset'] = offset

    if len(batch_data['pos'].shape) == 3:
        batch_data['pos'] = torch.func.rearrange(batch_data['pos'], 'b n c -> (b n) c')
    if len(batch_data['feat'].shape) == 3:
        batch_data['feat'] = torch.func.rearrange(batch_data['feat'], 'b n c -> (b n) c')
    
    return batch_data

class GraspPublishNode(Node):

    def __init__(self, args, params, metadata):
        super().__init__("grasp_pub_node")

        self.js_pub = JointStatePublisher(
            node = self,
            topic = args.topic_joint_state
        )

        self.js_sub = JointStateSubscriber(
            node = self,
            topic = args.topic_sub_joint_state
        )

        self.pcd_sub = PCDSubscriber(
            node = self,
            topic = args.topic_pcd
        )

        self.tf_sub = TFSubscriber(
            node = self
        )

        self.tf_pub = TFPublisher(
            node = self,
        )

        self.source_frame = 'world'
        self.camera_frame = 'cam'
        self.hand_target_frame = 'hand'
        self.hand_starting_frame = 'rh_forearm'

        model.eval()
        self.model = model

        self.params = params
        self.metadata = metadata

        self.debug = args.debug

    def callback(self):

        pts_msg = self.pcd_sub.latest_cloud
        cam_tf = self.tf_sub.read_tf(self.camera_frame, self.source_frame)

        joint_msg = self.js_sub.latest_msg
        hand_tf = self.tf_sub.read_tf(self.hand_starting_frame, self.source_frame)

        if pts_msg is None or cam_tf is None:
            return

        if joint_msg is None or hand_tf is None:
            return

        pts = pointcloud2_to_ndarray(pts_msg)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts['xyz'])
        if 'normals' in pts.dtype.names:
            pcd.normals = o3d.utility.Vector3dVector(pts['normals'])
        else:
            pcd.estimate_normals()
        
        hand_transform = tf2_to_ndarray(hand_tf)

        dt = np.dtype(list(zip(joint_msg.name, [(np.dtype('float64'), 1)]*24)), align=True)
        joint_value_list = list(map(tuple, np.expand_dims(joint_msg.position, axis=0)))

        structured_joint_values = np.array(joint_value_list, dtype=dt)
        joint_values = np.array(structured_joint_values[self.metadata.joint_names_].tolist()).squeeze()

        hand_translate_pred, joint_values_pred = self.gen_grasp(
            pcd,
            cam_tf,
            joint_values,
            hand_transform
        )

        hand_target_tf = ndarray_to_tf2(hand_translate_pred)

        self.tf_pub.write_tf(self.source_frame, self.hand_target_frame, hand_target_tf)
        self.js_pub.callback(self.metadata.joint_names_, joint_values_pred)

    def gen_grasp(self, pcd, camera_tf, joint_values, hand_transform):

        self.model.eps_model.set_scene_model(c = 3, num_points = len(pcd.points))

        trans_limits, joint_limits = self.metadata.limits

        if self.params.normalize:
            normalized_hand_translate = torch.tensor(normalize(hand_transform[:3,3:].T, trans_limits)).squeeze()
            normalized_joint_values = torch.tensor(normalize(joint_values, joint_limits))

        hand_point_joints = torch.cat(
                        [normalized_hand_translate, normalized_joint_values], 
                        dim=0).requires_grad_(True).unsqueeze(0)

        pcd.transform(tf2_to_ndarray(camera_tf))

        data = {
            'x': hand_point_joints.to(torch.float32),
            'pos': torch.tensor(np.expand_dims(np.asarray(pcd.points),axis=0)).to(torch.float32),
            'normal': torch.tensor(np.expand_dims(np.asarray(pcd.normals),axis=0)).to(torch.float32),
            'feat': torch.tensor(np.expand_dims(np.asarray(pcd.normals),axis=0)).to(torch.float32),
            'scene_rot_mat': torch.tensor(hand_transform).to(torch.float32)
        }

        data['offset'] = (torch.arange(data['pos'].shape[0]).to(dtype=torch.int32, device=device) + 1) * data['pos'].shape[1]
        data['pos'] = torch.func.rearrange(data['pos'], 'b n c -> (b n) c')
        data['feat'] = torch.func.rearrange(data['feat'], 'b n c -> (b n) c')

        # data = collate_fn_squeeze_pcd_batch(data)
        for key in data:
            if torch.is_tensor(data[key]):
                data[key] = data[key].to(device)

        outputs = model.sample(data)
        output = outputs.squeeze(1)[:, -1, :].to(torch.float64)

        translate = as_numpy(output.squeeze()[:3])
        joints = as_numpy(output.squeeze()[-24:])

        if self.params.normalize:
            translate = denormalize(translate, trans_limits)
            joints = denormalize(joints, joint_limits)

        output[:, 3:] = denormalize(output[:, 3:],joint_limits.as_tensor(self.params.device))
        output[:, :3] = denormalize(output[:, :3],trans_limits.as_tensor(self.params.device))

        if self.debug:

            surface_pcd = o3d.geometry.PointCloud()

            surface_pts = as_numpy(metadata.get_surface_points(exluded_links=[])).squeeze()

            surface_pcd.points = o3d.utility.Vector3dVector(surface_pts)

            o3d.visualization.draw_geometries([pcd, surface_pcd])

        self.metadata.reset_kinematics()

        return translate, joints

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
    )

    parser.add_argument(
        "--topic_joint_state",
        default="/desired_joint_states",
    )

    parser.add_argument(
        "--topic_sub_joint_state",
        default="/joint_states",
    )

    parser.add_argument(
        "--topic_pcd", "--pcd",
        default="/points"
    )

    parser.add_argument(
        "--path_params",
        default="params/default_sample.yaml",
        type=Path
    )

    parser.add_argument(
        "--path_model_load",
        default="models/example/model_epoch_699-26_10_13.pth",
        type=Path
    )

    parser.add_argument(
        "--debug",
        action='store_true'
    )

    args = parser.parse_args()
    rclpy.init()

    device = get_device()

    params = HandParams.from_yaml(args.path_params, device)

    metadata = HandMetadata(params)

    model = load_model(params, metadata, args.path_model_load, set_optimizer=True)

    gpn = GraspPublishNode(args, params, metadata)

    rate = gpn.create_rate(2)

    exec = rclpy.executors.MultiThreadedExecutor()
    exec.add_node(gpn)

    executor_thread = threading.Thread(target=exec.spin, daemon=True)
    executor_thread.start()

    try:
        while rclpy.ok():
            gpn.callback()
            rate.sleep()
    except KeyboardInterrupt:
        pass

    executor_thread.join()
    # rclpy.shutdown()
    print('done')
