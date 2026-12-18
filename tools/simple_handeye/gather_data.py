import numpy as np
from cv_bridge import CvBridge

from os.path import join, isdir
from os import makedirs
from shutil import rmtree
import yaml
import cv2 as cv

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo

from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

import threading

import detector

import argparse

class TFSubscriberNode(Node):
    def __init__(self, source_frame, target_frame, node_name='tf_reader'):
        super().__init__(node_name)

        self.source_frame = source_frame
        self.target_frame = target_frame

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def read_tf(self):
        try:
            t = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.source_frame,
                Time()
            )

            trans = t.transform.translation
            rot = t.transform.rotation

            self.get_logger().info(
                f"Translation: x={trans.x}, y={trans.y}, z={trans.z}"
            )
            self.get_logger().info(
                f"Rotation (quat): x={rot.x}, y={rot.y}, z={rot.z}, w={rot.w}"
            )

            return t

        except Exception as e:
            self.get_logger().warn(f"TF not available: {e}")
            return None

class ImageSubscriberNode(Node):
    def __init__(self, image_topic, info_topic, node_name):
        super().__init__(node_name)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_msg = None

        self.cam_info = None

        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.listener_callback,
            10)
        
        self.info_sub = self.create_subscription(
            CameraInfo,
            info_topic,
            self.info_listener_callback,
            10)

    def listener_callback(self, msg):

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        with self.lock:
            self.latest_frame = frame
            self.latest_msg = msg

    def info_listener_callback(self, msg):
        self.cam_info = msg

class UserNode(Node):
    def __init__(self, node_name, save_path, pose_method, tf_node, img_node):
        super().__init__(node_name)

        # nodes
        self.tf_node = tf_node
        self.img_node = img_node

        # setup args
        self.save_path = save_path
        self.pose_method = pose_method
        # active args
        self.exit_state = False
        self.cal_data = []
        self.bridge = CvBridge()

        # marker visualization test
        # self.aruco_dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_250)
        # self.aruco_params = cv.aruco.DetectorParameters()
        # self.aruco_detector = cv.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        self.setup_apriltag_detector()

        self.setup_dir()

    def setup_dir(self):
        if isdir(self.save_path):
            dir_state = input(f'dir {self.save_path} already exists. continue deleting and making new dir? (y/N) ')
            if dir_state == 'y' or dir_state == 'Y':
                rmtree(self.save_path)
            else:
                self.exit_state = True
                exit()
        makedirs(self.save_path, exist_ok=True)
        makedirs(join(self.save_path, 'image'), exist_ok=True)
        makedirs(join(self.save_path, 'poses'), exist_ok=True)

    def show_current_img(self, frame, msg):

        # marker visualization test
        # frame_vis = self.detect_and_draw(frame.copy())
        # cv.imshow("Image Window", 
        #    cv.resize(frame_vis, (960, 600)))

        marked_frame, __ = self.apriltag_detector.draw_marker_codes(frame.copy())

        cv.imshow("Image Window", 
            cv.resize(marked_frame, (960, 600)))

        key = cv.waitKey(1)

        if key == 32:
            self.get_logger().info("Trying to save")
            tf = self.tf_node.read_tf()
            if tf is not None and frame is not None and frame.size > 0:
                # print('Saving...')
                self.get_logger().info("Saving pose and image")
                self.save_pose_img(tf, frame, msg)
            elif tf is None:
                self.get_logger().warn("TF not received")
            elif frame is None or frame.size < 0:
                self.get_logger().warn("Image not received")

        elif key == 113:
            cam_info = self.img_node.cam_info
            if cam_info is not None:
                self.get_logger().info("Camera info received")
                self.save_calib_yaml(cam_info)
            else:
                self.get_logger().warn("No camera info received")
            self.exit_state = True

    def setup_apriltag_detector(self):
        self.tag_params = detector.TagParams().scale()
        self.cam_params = detector.CameraParams(np.identity(4), detector.Intrinsics)
        
        self.apriltag_detector = detector.Detector(self.cam_params, self.tag_params)

    def save_pose_img(self, tf, frame, msg):

        image_save_path = join(self.save_path, 'image')
        pose_save_path = join(self.save_path, 'poses')

        if self.pose_method == 'tf':
            position_board = tf.transform.translation
            orientation_board = tf.transform.rotation

            trans = np.array([
                position_board.x, 
                position_board.y, 
                position_board.z
            ])
            quat = np.array([
                orientation_board.x, 
                orientation_board.y, 
                orientation_board.z, 
                orientation_board.w
            ])

            transform_dict = {
                'x': float(trans[0]),
                'y': float(trans[1]),
                'z': float(trans[2]),
                'qx': float(quat[0]),
                'qy': float(quat[1]),
                'qz': float(quat[2]),
                'qw': float(quat[3])
            }

        stamp = msg.header.stamp.sec

        self.get_logger().info(f"{stamp}")

        cv.imwrite(join(image_save_path, f'{stamp}.png'), frame)
        with open(join(pose_save_path, f'{stamp}.yaml'), 'w') as yaml_file:
            yaml.dump(transform_dict, yaml_file, default_flow_style=False)

        self.get_logger().info("Saved")

    def save_calib_yaml(self, cam_info):
        cam_p = cam_info.p
        cam_d = cam_info.d

        intrinsics = {
            'intrinsics': {
                'fx': float(cam_p[0]),
                'fy': float(cam_p[5]),
                'cx': float(cam_p[2]),
                'cy': float(cam_p[6]),
            },
            'distortion': {
                'k1': float(cam_d[0]),
                'k2': float(cam_d[1]),
                't1': float(cam_d[2]),
                't2': float(cam_d[3]),
                'k3': float(cam_d[4]),
            },
            'static_camera': False
        }

        with open(join(self.save_path, 'cal_data.yaml'), 'w') as f:
            yaml.dump(intrinsics, f, default_flow_style=False)

        self.get_logger().info("Config file saved")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog="get_data",
        usage="get_data.py [--source src-frame] [--target target-frame] [--output_path <path to colleted data>] [--cam CAM] [--cam_info CAM_INFO]",
    )

    parser.add_argument(
        "--source",
        help="source frame for tf",
        default="base",
        # default="ee_link",
    )

    parser.add_argument(
        "--target",
        help="target frame for tf",
        default="target",
        # default="base_link",
    )

    parser.add_argument(
        "--output_path",
        help="path to save collected images and poses",
        default="recordings/test",
    )

    parser.add_argument(
        "--cam",
        help="cameras topic to aquire images",
        default="/basler_dart/camera_0/image_raw",
        # default="/camera/camera/color/image_raw",
    )

    parser.add_argument(
        "--cam_info",
        help="cameras topic to aquire camera info",
        default="none",
        # default="/camera/camera/color/camera_info",
    )

    args = parser.parse_args()

    rclpy.init()

    tf_node = TFSubscriberNode(
        source_frame=args.source,
        target_frame=args.target,
        node_name='tf_reader'
    )

    img_node = ImageSubscriberNode(
        image_topic=args.cam,
        info_topic=args.cam_info,
        node_name='img_subscriber'
    )

    user_node = UserNode(
        save_path=args.output_path,
        node_name='user_node',
        pose_method='tf',
        tf_node=tf_node,
        img_node=img_node
    )

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(tf_node)
    executor.add_node(img_node)
    executor.add_node(user_node)

    executor_thread = threading.Thread(target=executor.spin, daemon=True)
    executor_thread.start()

    try:
        while rclpy.ok() and not user_node.exit_state:
            with img_node.lock:
                frame = img_node.latest_frame
                msg = img_node.latest_msg

            if frame is not None and msg is not None:
                user_node.show_current_img(frame, msg)

    except KeyboardInterrupt:
        cv.destroyAllWindows()

    rclpy.shutdown()
    executor_thread.join()