import torch
import numpy as np
import pickle
import os
from typing import Dict
from scipy.spatial.transform import Rotation
import open3d as o3d
import yaml
from pathlib import Path

from models.ddpm import DDPM
from models.unet import UNetModel
from utils.utils import HandParams_, HandParams, HandMetadata, load_model, get_device, as_numpy
from optimizer.grasp_with_object import GraspWithObject
from datasets.dataloader import normalize, denormalize

import rclpy
from rclpy.node import Node
# from sensor_msgs.msg import JointState, PointCloud2
# from sensor_msgs_py import point_cloud2
# from tf2_ros import TransformListener, Buffer
# from tf2_ros import TransformListener, TransformBroadcaster
# from geometry_msgs.msg import TransformStamped
from ros2_subscribers import PCDSubscriber, TFSubscriber, tf2_to_ndarray, pointcloud2_to_ndarray
from ros2_publishers import JointStatePublisher, TFPublisher, ndarray_to_tf2

import argparse
import threading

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

        model.eval()
        self.model = model

        self.params = params
        self.metadata = metadata

    def callback(self):

        pts = self.pcd_sub.latest_cloud
        cam_tf = self.tf_sub.read_tf(self.camera_frame, self.source_frame)

        if pts is None and cam_tf is None:
            return

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud2_to_ndarray(pts))
        pcd.estimate_normals()

        joint_values = np.zeros((24))
        hand_transform = np.identity(4)

        hand_translate, joint_values = self.gen_grasp(
            pcd,
            cam_tf,
            joint_values,
            hand_transform
        )

        # if self.debug:
        #     self.tf_pub.write_tf('world', link[0], joint_tf)

        hand_target_tf = ndarray_to_tf2(hand_translate)

        self.tf_pub.write_tf(self.source_frame, self.hand_target_frame, hand_target_tf)
        self.js_pub.callback(self.metadata.joint_names_, joint_values)

    def gen_grasp(self, pcd, camera_, joint_values, hand_transform):

        self.model.eps_model.set_scene_model(c = 3, num_points = len(pcd.points))

        trans_limits, joint_limits = self.metadata.limits

        if self.params.normalize:
            normalized_hand_translate = torch.tensor(normalize(hand_transform[:3,3:].T, trans_limits)).squeeze()
            normalized_joint_values = torch.tensor(normalize(joint_values, joint_limits))

        hand_point_joints = torch.cat(
                        [normalized_hand_translate, normalized_joint_values], 
                        dim=0).requires_grad_(True).unsqueeze(0)

        data = {
            'x': hand_point_joints.to(torch.float32),
            'pos': torch.tensor(np.expand_dims(np.asarray(pcd.points),axis=0)).to(torch.float32),
            'normal': torch.tensor(np.expand_dims(np.asarray(pcd.normals),axis=0)).to(torch.float32),
            'feat': torch.tensor(np.expand_dims(np.asarray(pcd.normals),axis=0)).to(torch.float32),
            'scene_rot_mat': torch.tensor(hand_transform).to(torch.float32)
        }

        data = collate_fn_squeeze_pcd_batch(data)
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

        output[:, 3:] = denormalize(output[:, 3:],joint_limits.as_tensor('cuda'))
        output[:, :3] = denormalize(output[:, :3],trans_limits.as_tensor('cuda'))

        contact_points = model.optimizer.hand_model.get_dis_keypoints()
        hand_points = model.optimizer.hand_model.get_surface_points(output.to(torch.float32), exluded_links=[])

        hand_pcd = o3d.geometry.PointCloud()
        contact_pcd = o3d.geometry.PointCloud()

        hand_pcd.points = o3d.utility.Vector3dVector(hand_points.detach().cpu().numpy().squeeze())
        contact_pcd.points = o3d.utility.Vector3dVector(contact_points.detach().cpu().numpy().squeeze())

        # contact_pcd.translate(np.array([0.2, 0 ,0]))

        o3d.visualization.draw_geometries([pcd, hand_pcd])

        return translate, joints

def saveWeights(model, URL = './test0.pth', saveStateOnly = True):
    print("Saving weights...")
    if saveStateOnly:
        torch.save(model.state_dict(), URL)
    else:
        torch.save(model, URL)
    print("Done saving")

def loadWeights(model, URL = './test0.pth', loadOnlyWeights = True):
    print(f"Loading weights from {URL}...")
    
    if loadOnlyWeights:
        state_dict = torch.load(URL, weights_only=loadOnlyWeights)
        model.load_state_dict(state_dict)
    else:
        model = torch.load(URL, weights_only=loadOnlyWeights)
    print('Model loaded')
    return model

def load_data(path = 'data/Realdex/Realdex'):
    print('Loading data')
    scene_path = os.path.join(path, 'object_pcds_nors.pkl')
    data_path = os.path.join(path, 'realdex_shadowhand_downsample.pt')

    object_nors = pickle.load(open(scene_path, 'rb'))
    grasp_data = torch.load(data_path)

    print('Done loading')
    return grasp_data, object_nors

def grasp_pub(model, pcd, pcd_position, device=None, item_name: str = 'cylinder'):
    print('Started grasp')

    model.eval()
    hl = HandParams_()
    # _joint_angle_lower, _joint_angle_upper = hl.get_joint_limits()
    # _global_trans_lower, _global_trans_upper = hl.get_global_limits()
    # model.set_joint_limits(_joint_angle_lower, _joint_angle_upper)
    # model.set_global_limits(_global_trans_lower, _global_trans_upper)
    # model.optimizer.set_joint_limits(_joint_angle_lower, _joint_angle_upper)
    # model.optimizer.set_global_limits(_global_trans_lower, _global_trans_upper)

    hand_point = torch.tensor(np.zeros(3))
    joint_values = torch.tensor(np.zeros(24))
    
    normalized_hand_point = hl.trans_normalize(global_trans=hand_point.cpu()).cuda()
    normalized_joint_values = hl.angle_normalize(joint_angle=joint_values.cpu()).cuda()
    
    hand_point_joints = torch.cat(
                [normalized_hand_point, normalized_joint_values], 
                dim=0).requires_grad_(True).unsqueeze(0)
    
    # hand_rotation = np.expand_dims(np.identity(3),0)
    hand_rotation = np.expand_dims(Rotation.from_quat(np.array([0, 0, 0, 1]), scalar_first=False).as_matrix(),0)
    # o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    mesh = o3d.geometry.PointCloud()
    mesh.points = o3d.utility.Vector3dVector(pcd[:,:3])
    # mesh.normals = o3d.utility.Vector3dVector(pcd[:,3:])
    mesh.estimate_normals(fast_normal_computation = False)
    # mesh = mesh.random_down_sample(0.5)
    T_w_o = np.identity(4)
    T_w_o[:3,3:] = pcd_position[0].reshape(3,1)
    object_rotation = Rotation.from_quat(pcd_position[1]).as_matrix()
    T_w_o[:3,:3] = object_rotation
    mesh.transform(T_w_o)
    # mesh.normals = o3d.utility.Vector3dVector(pcd[:,3:])
    # mesh.estimate_normals(fast_normal_computation = False)

    object_points = np.expand_dims(np.asarray(mesh.points), axis=0)
    object_normals = np.expand_dims(np.asarray(mesh.normals), axis=0)

    model.eps_model.set_scene_model(c = 3, num_points = object_points.shape[1])

    data = {
        'x': hand_point_joints.to(torch.float32),
        'pos': torch.tensor(object_points).to(torch.float32),
        'normal': torch.tensor(object_normals).to(torch.float32),
        'feat': torch.tensor(object_normals).to(torch.float32),
        'scene_rot_mat': torch.tensor(hand_rotation).to(torch.float32),
        'scene_id': item_name
    }

    data = collate_fn_squeeze_pcd_batch(data)
    for key in data:
        if torch.is_tensor(data[key]):
            data[key] = data[key].to(device)

    outputs = model.sample(data)
    output = outputs.squeeze(1)[:, -1, :].to(torch.float64)

    output[:, 3:] = hl.angle_denormalize(joint_angle=output[:, 3:].cpu()).to(device)
    output[:, :3] = hl.trans_denormalize(global_trans=output[:, :3].cpu()).to(device)

    # model.optimizer.hand_model.get_keypoints(outputs.to(torch.float32))
    predicted_links = model.optimizer.hand_model.current_status
    predicted_link_tips = [[link, predicted_links[link]._matrix[:,:3,3:]] for link in predicted_links if link.find('tip') != -1]

    pred_hand_point = output[:, :3].cpu().detach().numpy().flatten()
    pred_hand_joints = output[:, 3:].cpu().detach().numpy().flatten()

    contact_points = model.optimizer.hand_model.get_dis_keypoints()
    hand_points = model.optimizer.hand_model.get_surface_points(output.to(torch.float32), exluded_links=[])

    hand_pcd = o3d.geometry.PointCloud()
    contact_pcd = o3d.geometry.PointCloud()

    hand_pcd.points = o3d.utility.Vector3dVector(hand_points.detach().cpu().numpy().squeeze())
    contact_pcd.points = o3d.utility.Vector3dVector(contact_points.detach().cpu().numpy().squeeze())

    # contact_pcd.translate(np.array([0.2, 0 ,0]))

    o3d.visualization.draw_geometries([mesh, hand_pcd])

    print(f'Item {item_name}')
    print(f'Item translate {pcd_position[0]}')
    print(f'Item rotation {pcd_position[1]}')
    print(f'Translate {pred_hand_point}')
    print(f'Joints {pred_hand_joints}')
    for link, value in predicted_link_tips:
        print(f'{link}: {value.cpu().detach().numpy().flatten()}')

    return item_name, output, hl._joint_names, predicted_link_tips

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
    )

    parser.add_argument(
        "--topic_joint_state",
        default="/desired_joint_states",
    )

    parser.add_argument(
        "--topic_pcd", "--pcd",
        default="/points"
    )

    parser.add_argument(
        "--params_path",
        default="params/default_sample.yaml",
        type=Path
    )

    parser.add_argument(
        "--path_model_load",
        default="models/example/model_epoch_699-26_10_13.pth",
        type=Path
    )

    args = parser.parse_args()
    rclpy.init()

    device = get_device()

    params = HandParams.from_yaml(args.params_path, device)

    metadata = HandMetadata(params)

    model = load_model(params, metadata, args.path_model_load, set_optimizer=True)

    gpn = GraspPublishNode(args, params, metadata)

    # params = yaml.safe_load(open(args.paramsPath, 'r'))

    # model = UNetModel(params['UNetModel'], device).to(device)
    # model = DDPM(model, False, device, params['DDPM']).to(device)
    # optim = GraspWithObject(params['grasp_with_object'], device)
    # model.set_optimizer(optim)

    # load_model = True
    # if load_model:
    #     model = loadWeights(model, URL=args.model, loadOnlyWeights=True)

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

    # js_node_pub = JointStatePublisherNode(
    #     pose_topic=args.joint_state,
    #     node_name='model_states'
    # )

    # pcd_node_sub = PCDSubscriberNode(
    #     pose_topic = args.pcd,
    #     node_name = 'pcd_for_model'
    # )

    # tf_node_sub = TFSubscriberNode(
    #     node_name = 'tf_sub'
    # )

    # tf_node_pub = TFPublisherNode(
    #     node_name = 'tf_pub'
    # )

    # object, pose_and_joints, joint_name_order = grasp_pub(model, device=device, item_name='cylinder')
    # rate = tf_node_sub.create_rate(2)

    # executor = rclpy.executors.MultiThreadedExecutor()
    # executor.add_node(js_node_pub)
    # executor.add_node(pcd_node_sub)
    # executor.add_node(tf_node_sub)

    # executor_thread = threading.Thread(target=executor.spin, daemon=True)
    # executor_thread.start()

    # object_tf = None
    # object = None
    # item = args.item
    # source_tf = 'world'
    # # target_tf = 'obj_pcd'
    # target_tf = 'cam'

    # print(f'Subscribing to {args.pcd}')
    # print(f'Publishing {args.joint_state}')
    # try:
    #     while rclpy.ok():
    #         pcd_msg = pcd_node_sub.latest_msg
    #         object_tf = tf_node_sub.read_tf(source_tf, target_tf)

    #         if object_tf is None:
    #             rate.sleep()
            
    #         if pcd_msg is not None and object_tf is not None:
    #             # print('Generating grasp')
    #             if pcd_msg.data.shape == 0:
    #                 continue

    #             if object is None:
    #                 object, pose_and_joints, joint_name_order, pred_links = grasp_pub(model, device=device, pcd=pcd_msg, pcd_position=object_tf, item_name=item)
    #                 joint_name_order = [f'rh_{joint}' for joint in joint_name_order]

    #             for link in pred_links:
    #                 tf = numpy_to_tf2(link[1].cpu().detach().numpy())
    #                 tf_node_pub.write_tf('world', link[0], tf)
    #             js_node_pub.callback(joint_name_order, pose_and_joints[:, 3:].cpu().detach().numpy())
    #             pcd_node_sub.latest_msg = None
    #             object_tf = None
    # except KeyboardInterrupt:
    #     # rclpy.shutdown()
    #     pass

    # rclpy.shutdown()
    print('done')
