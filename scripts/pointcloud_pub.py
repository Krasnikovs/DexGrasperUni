import numpy as np
import cv2 as cv
import open3d as o3d
from scipy.spatial.transform import Rotation
import yaml
from typing import Dict, Callable, List
import threading
import argparse
from os.path import join
from dataclasses import dataclass

import rclpy
from rclpy.node import Node

# from ros2_subscribers import ImageSubscriber
# from ros2_publishers import TFPublisher, PCDPublisher
from utils.ros2 import ImageSubscriber
from utils.ros2 import TFPublisher, PCDPublisher
from sensor_msgs.msg import CameraInfo

# from collections import OrderedDict

@dataclass
class Intrinsics:

    K: np.ndarray = np.identity(3)
    D: np.ndarray = np.zeros(5)
    alpha: int = 0
    xi: int = 0
    w: int = -1
    h: int = -1

    @classmethod
    def load_file(cls, path: str, w: int = 640, h: int = 480):

        path = join(path, "cal_data.yaml")

        with open(path, "r") as f:
            calib = yaml.safe_load(f)

        camera_model = 'pinhole'
        if 'camera_model' in calib:
            camera_model = calib['camera_model']

        K = np.identity(3)
        if isinstance(calib["intrinsics"], list):
            K[0,0] = calib["intrinsics"][0]
            K[1,1] = calib["intrinsics"][1]
            K[0,2] = calib["intrinsics"][2]
            K[1,2] = calib["intrinsics"][3]
        elif isinstance(calib["intrinsics"], dict):
            K[0,0] = calib["intrinsics"]["fx"]
            K[1,1] = calib["intrinsics"]["fy"]
            K[0,2] = calib["intrinsics"]["cx"]
            K[1,2] = calib["intrinsics"]["cy"]
        D = np.zeros(5)

        if camera_model == 'pinhole' and 'distortion' in calib:
            if isinstance(calib["distortion"], list):
                D = np.array(calib["distortion"])
            elif isinstance(calib["distortion"], dict):
                D[0] = calib["distortion"]["k1"]
                D[1] = calib["distortion"]["k2"]
                D[2] = calib["distortion"]["t1"]
                D[3] = calib["distortion"]["t2"]
                D[4] = calib["distortion"]["k3"]

        alpha = 0
        xi = 0
        if camera_model == 'ds' and 'distortion' in calib:
            alpha = calib['distortion']['alpha']
            xi = calib['distortion']['xi']

        return cls(K=K,D=D,alpha=alpha,xi=xi,w=w,h=h)

class CameraParams:

    def __init__(self, intr: Intrinsics | CameraInfo):
        if isinstance(intr, Intrinsics):
            self.K = intr.K
            self.D = intr.D
            self.width, self.height = intr.w, intr.h
            self.alpha, self.xi = intr.alpha, intr.xi
        elif isinstance(intr, CameraInfo):
            self.K = intr.k.reshape(3,3)
            self.D = intr.d
            self.width, self.height = intr.width, intr.height
            self.alpha, self.xi = None, None

class PCDFilter(Node):
    def __init__(self, args: argparse.Namespace | Dict[str, str | List[str]]): # can test | more
        super().__init__("pcd_filter_node")

        if args.topic_pcd is None:
            self.get_logger().error(f"No value provided for pcd topic")
            return

        if args.path_handeye is None:
            self.get_logger().error(f"No value provided for handeye calibration result path")
            return

        if not args.path_depth_info is None:
            self.get_logger().info(f"Found path for depth image params. Ignoring depth info topic")
            self.load_cam_params(args.path_depth_info)

        elif args.topic_depth_info is None:
            self.get_logger().error(f"No value provided for depth info topic")
            return

        self.cam_params = None
        self.depth_sub = None
        # maybe can make pcd method in a function, that is called here
        if not args.path_mesh is None:
            self.get_logger().info(f"Found path for mesh file. Ignoring depth topic")
            self.get_logger().info(f"For pointcloud using file {args.path_mesh}")
            self.pcd = o3d.io.read_triangle_mesh(args.path_mesh)
            # read_pcd_file
            self.to_pcd = self.file_to_pcd

        elif args.topic_depth is None:
            self.get_logger().error(f"No value provided for depth topic")
            return

        else:
            self.depth_sub = ImageSubscriber(
                node=self,
                image_topic=args.topic_depth,
                info_topic=args.topic_depth_info
            )
            self.get_logger().info(f"Using depth topic {args.topic_depth}")
            if args.debug:
                cv.namedWindow("Depth window", cv.WINDOW_NORMAL)
                cv.resizeWindow("Depth window", (640, 480))

            if not args.topic_rgb is None:
                self.rgb_sub = ImageSubscriber(
                    node=self,
                    image_topic=args.topic_rgb
                )
                self.get_logger().info(f"Using rgb topic {args.topic_rgb}")
                if args.debug:
                    cv.namedWindow("RGB window", cv.WINDOW_NORMAL)
                    cv.resizeWindow("RGB window", (640, 480))
                self.to_pcd = self.rgbd_to_pcd

            else:
                self.rgb_sub = None
                self.to_pcd = self.depth_to_pcd

        self.tf_pub = TFPublisher(
            node=self
        )

        self.pcd_pub = PCDPublisher(
            node=self,
            pcd_topic = args.topic_pcd
        )

        self.load_handeye(args.path_handeye)

        self.get_logger().info(f"Pointcloud will be published to topic {args.topic_pcd} with frame id {'cam'}")

        self.debug = args.debug

        # freq = 0.5
        # self.timer = self.create_timer(freq, self.callback)

    def callback(self):

        if self.cam_params is None and self.depth_sub is not None:
            if self.depth_sub.latest_info_msg is None:
                self.get_logger().warning(f"A value for depth camera parameters, has not been recieved from topic: {self.depth_sub.info_sub.topic}")
                return
            self.cam_params = CameraParams(self.depth_sub.latest_info_msg)
            self.get_logger().info(f"Depth camera parameters: {self.cam_params}")

        if self.debug:
            cv.imshow("Depth window", self.depth_sub.latest_frame)

            if not self.rgb_sub is None:
                np_image = self.rgb_sub.latest_frame
                np_image = cv.cvtColor(np_image, cv.COLOR_BGR2RGB)
                cv.imshow("RGB window", np_image)

            key = cv.waitKey(1)
            # if key == 113:
            #     exit

        self.tf_pub.write_tf('world', 'cam', self.T_b_c)

        pcd = self.to_pcd()
        pcd.estimate_normals()
        # pcd = np.asarray(pcd.points)[np.where(np.asarray(pcd.points)[:,2] < 0.75)]

        self.pcd_pub.callback(pcd, 'cam')
        # self.pcd_pub.callback(pcd, 'cam')
        # or make publishing function

    def depth_to_pcd(self):
        frame = self.depth_sub.latest_frame

        o3d_cam_params = o3d.camera.PinholeCameraIntrinsic(self.cam_params.width, self.cam_params.height, self.cam_params.K)
        o3d_image = o3d.geometry.Image(frame.astype(np.float32))
        pcd = o3d.geometry.PointCloud.create_from_depth_image(o3d_image, o3d_cam_params)

        return pcd

    def rgbd_to_pcd(self):
        color_frame = self.rgb_sub.latest_frame
        depth_frame = self.depth_sub.latest_frame

        o3d_cam_params = o3d.camera.PinholeCameraIntrinsic(self.cam_params.width, self.cam_params.height, self.cam_params.K)

        o3d_color_image = o3d.geometry.Image(color_frame.astype(np.float32))
        o3d_depth_image = o3d.geometry.Image(depth_frame.astype(np.float32))
        rgbd_image = o3d.geometry.RGBDImage().create_from_color_and_depth(
            color = o3d_color_image,
            depth = o3d_depth_image
        )

        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, o3d_cam_params)

        return pcd

    def file_to_pcd(self):
        return self.pcd.sample_points_uniformly(len(self.pcd.vertices))

    def read_pcd_file(self):
        pass

    def load_cam_params(self, path):
        intrinsics = Intrinsics.load_file(path)
        self.cam_params = CameraParams(self.T_b_w, intrinsics)

    def load_handeye(self, path):
        with open(path, 'r') as f:
            calib = yaml.safe_load(f)

        # yaml.add_representer(OrderedDict, represent_dict_order)
        # yaml.dump(d, open('test.yaml', 'w'), default_flow_style=None)

        self.T_b_c = np.identity(4)
        self.T_b_c[:3,:3] = Rotation.from_quat(calib['T_b_c']['xyzw'], scalar_first=False).as_matrix()
        self.T_b_c[:3,3:] = np.array([calib["T_b_c"]["xyz"]]).T

        # self.T_g_c = np.identity(4)
        # T_g_c_quat = np.array([
        #     calib["T_g_c"]["qw"],
        #     calib["T_g_c"]["qx"],
        #     calib["T_g_c"]["qy"],
        #     calib["T_g_c"]["qz"]
        # ])
        # self.T_g_c[:3,:3] = Rotation.from_quat(T_g_c_quat, scalar_first=True).as_matrix()
        # self.T_g_c[:3,3:] = np.array([
        #     calib["T_g_c"]["x"],
        #     calib["T_g_c"]["y"],
        #     calib["T_g_c"]["z"]
        # ]).reshape(3,1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--topic_depth", "--topic_img",
        help="cameras topic to aquire images",
        default="/camera/camera/depth/image_rect_raw",
    )

    parser.add_argument(
        "--topic_pcd", "--pcd",
        help="cameras topic to aquire images",
        default="/points",
    )

    parser.add_argument(
        "--topic_depth_info",
        help="cameras topic to aquire camera info",
        default="/camera/camera/depth/camera_info",
    )

    parser.add_argument(
        "--topic_rgb",
        help="cameras topic to aquire images",
        default="/camera/camera/color/image_raw",
    )

    parser.add_argument(
        "--path_depth_info",
        help="cameras topic to aquire images"
    )

    parser.add_argument(
        "--path_handeye",
        help="cameras topic to aquire images",
        default="params/apriltag_calib.yaml"
    )

    parser.add_argument(
        "--path_mesh",
        help="cameras topic to aquire images",
        default="datasets/Realdex/Realdex/meshdata/box.obj"
    )

    parser.add_argument(
        '--debug',
        action='store_true'
    )

    args = parser.parse_args()
    rclpy.init()

    pf = PCDFilter(args)

    rate = pf.create_rate(2)

    exec = rclpy.executors.MultiThreadedExecutor()
    exec.add_node(pf)

    executor_thread = threading.Thread(target=exec.spin, daemon=True)
    executor_thread.start()

    try:
        while rclpy.ok():
            pf.callback()
            rate.sleep()
            
    except KeyboardInterrupt:
        cv.destroyAllWindows()
        pass

    # rclpy.shutdown()
    executor_thread.join()