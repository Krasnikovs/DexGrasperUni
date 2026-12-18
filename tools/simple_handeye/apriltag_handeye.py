import numpy as np
import yaml
import cv2 as cv
import glob
from scipy.spatial.transform import Rotation
from typing import List, Tuple, Iterable
from os.path import join, split
from os.path import exists
from transform import Transform
import matplotlib.pyplot as plt

import argparse

import detector

# Model:
# tag36h11 0.159m

def Tseq_to_Rtseq(poses: Iterable[np.ndarray], invert = False) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    if invert:
        lp = [np.linalg.inv(_p) for _p in poses]
    else:
        lp = list(poses)
    R = [p[:3,:3] for p in lp]
    t = [p[:3,3] for p in lp]
    return R, t

def Rt_to_T(R: np.ndarray, t: np.ndarray):
    T = np.identity(4)
    T[:3,:3] = R
    T[:3,3:] = t
    return T

def sglob(directory: str, pattern: str):
    return sorted(glob.glob(join(directory, pattern)))

class HandEyeDataset:

    def __init__(self, path: str, scale: float, shape: np.ndarray, invert_robot: bool = False, robot_is_inverted: bool = True):

        self.tag_params = detector.TagParams().scale(scale, shape)
        self.cam_params = detector.CameraParams(np.identity(4), detector.Intrinsics.from_handeye(path))
        
        self.detector = detector.Detector(self.cam_params, self.tag_params)

        image_files = sglob(path, "image*/*.png")
        pose_files = sglob(path, "pose*/*.yaml")

        print(f"[INFO] Searching path {path}")
        print(f"[INFO] Found {len(image_files)} images and {len(pose_files)} pose files")
        if len(image_files) == 0 or len(pose_files) == 0:
            raise RuntimeError("No input files found. Check directory structure.")

        camera_poses = []
        gripper_poses = []
        self.images = []
        self.time_stamps = []

        needs_inversion = not robot_is_inverted

        if tag_shape.shape[0] > 4:
            ppfi = self.detector.m_pose_points_from_img
        else:
            ppfi = self.detector.pose_points_from_img

        for image_file in image_files:
            img_timestamp = split(image_file)[-1][:-4]
            print(f'detecting {split(image_file)[-1][:-4]} poses')
            if exists(join(path, f'poses/{img_timestamp}.yaml')):
                pose_file = join(path, f'poses/{img_timestamp}.yaml')
            elif exists(join(path, f'pose/{img_timestamp}.yaml')):
                pose_file = join(path, f'pose/{img_timestamp}.yaml')
            else:
                print(f"[WARN] Pose with same timestamp {image_file} not found")
                continue
            
            img = cv.imread(image_file, cv.IMREAD_GRAYSCALE)

            success, T_cam_w, __ = ppfi(img)
            
            if success:

                self.time_stamps.append(split(image_file)[-1][:-4])

                self.images.append(img)

                # T_cam_w = np.linalg.inv(T_cam_w)
                camera_poses.append(T_cam_w)

                with open(pose_file, 'r') as f:
                    pfdict = yaml.safe_load(f)
                
                R = Rotation.from_quat(
                    [
                        pfdict["qx"],
                        pfdict["qy"],
                        pfdict["qz"],
                        pfdict["qw"]
                    ]
                ).as_matrix()

                t = np.array(
                    [
                        pfdict["x"],
                        pfdict["y"],
                        pfdict["z"],
                    ], float)

                T_base_grp = np.identity(4)
                T_base_grp[:3,:3] = R 
                T_base_grp[:3,3] = t

                if needs_inversion:
                    T_base_grp = np.linalg.inv(T_base_grp)

                gripper_poses.append(T_base_grp)

            else:
                print(f"[WARN] Tag detection failed: {image_file}")
                continue
        
        self.camera_extrinsics = np.stack(camera_poses)
        self.gripper_poses = np.stack(gripper_poses)

        self.T_b_w = np.identity(4)
        self.T_g_c = np.identity(4)
            
    def show(self):
        
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

        Transform.id().draw_on_ax(ax, scale=0.3, text="base")
        
        # Transform(self.T_b_w).draw_on_ax(ax, text="world")

        # for i, (T_b_g, T_c_w) in enumerate(zip(self.gripper_poses[:4], self.camera_extrinsics[:4])):
        #     # if i > 2:
        #     #     break
        #     (Transform(self.T_b_w) @ Transform(T_c_w).inv()).draw_on_ax(ax, text=f"cam_from_w{i}")
        #     # (Transform(T_b_g) @ Transform(self.T_g_c)).draw_on_ax(ax, text=f"cam_from_g{i}")
        #     # (Transform(self.T_b_w) @ Transform(T_w_c)).draw_on_ax(ax, text=f"cam_{i}")
        #     Transform(T_b_g).inv().draw_on_ax(ax, text=f"grt_{i}")
        #     # Transform(T_b_g).draw_on_ax(ax, text=f"grt_{i}_non_inv")

        for i, (T_b_g, T_c_w) in enumerate(zip(self.gripper_poses[:4], self.camera_extrinsics[:4])):
            (Transform(T_b_g).inv() @ Transform(self.T_g_c)).draw_on_ax(ax, text=f"cam_from_g{i}")
            (Transform(T_b_g).inv() @ Transform(self.T_g_c) @ Transform(T_c_w)).draw_on_ax(ax, text=f"world_{i}")
            Transform(T_b_g).inv().draw_on_ax(ax, text=f"grt_{i}")

        # ax.set_aspect('auto')
        # plt.ion()
        plt.show()

    def calculate_estimate(self, image, pose):
        rvec = pose[:3, :3]
        tvec = pose[:3, 3]

        estimate_pixel, jacobian = cv.projectPoints(self.tag_params.corners, rvec, tvec, self.cam_params.K, self.cam_params.D, image)

        return estimate_pixel[:, 0]

    def draw_estimate(self, estimate_pixel, image):
        for pixel in estimate_pixel:
            image = cv.circle(image, pixel.astype(int), 2, (0, 0, 255), 2)

        return image

    def draw_img(self):
        self.marked_image = []
        detected_dispertion_img = np.zeros((480, 848, 3))
        estimate_dispertion_img = np.zeros((480, 848, 3))
        draw_timestamp = False

        for image_count in range(len(self.images)):
            color_image = cv.cvtColor(self.images[image_count], cv.COLOR_GRAY2BGR)
            m_img, detected_corner = self.detector.draw_marker_codes(color_image)

            T_w_c = np.linalg.inv(self.T_b_w) @ np.linalg.inv(self.gripper_poses[image_count]) @ (self.T_g_c)
            # T_c_w = np.linalg.inv(self.T_g_c) @ (self.gripper_poses[image_count]) @ (self.T_b_w)

            estimate_pixel = self.calculate_estimate(color_image, np.linalg.inv(T_w_c))
            if draw_timestamp:
                m_img = cv.putText(m_img, self.time_stamps[image_count], (10, 30), cv.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                m_img = cv.putText(m_img, f'x: {self.gripper_poses[image_count][:3,3:][0]}', (10, 45), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1)
                m_img = cv.putText(m_img, f'y: {self.gripper_poses[image_count][:3,3:][1]}', (10, 60), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1)
                m_img = cv.putText(m_img, f'z: {self.gripper_poses[image_count][:3,3:][2]}', (10, 75), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1)
            # estimate_pixel = self.calculate_estimate(color_image, (T_c_w))
            self.marked_image.append(self.draw_estimate(estimate_pixel, m_img))
            detected_dispertion_img = self.draw_estimate(detected_corner, detected_dispertion_img)
            estimate_dispertion_img = self.draw_estimate(estimate_pixel, estimate_dispertion_img)

            try:
                all_projected = np.append(all_projected, estimate_pixel, axis=0)
                all_detected = np.append(all_detected, detected_corner, axis=0)
            except:
                all_projected = estimate_pixel.copy()
                all_detected = detected_corner.copy()

        cv.imwrite(f'./detected_dispertion.png', detected_dispertion_img)
        cv.imwrite(f'./estimate_dispertion.png', estimate_dispertion_img)
        self.all_deviations = all_detected - all_projected
        self.all_distances = np.linalg.norm(self.all_deviations, axis=-1)
        self.mean_distance = self.all_distances.mean()
        self.std_distance = np.std(self.all_distances, axis=0)

    def show_img(self):
        img_count = 0
        full_img_count = len(self.marked_image)

        print(f'Mean: {self.mean_distance}')
        print(f'Min (pixels): {np.min(self.all_distances)}')
        print(f'Max (pixels): {np.max(self.all_distances)}')
        print(f'Std: {self.std_distance}')

        while True:
            cv.imshow('image', cv.resize(self.marked_image[img_count], (1344, 840)))
            
            pressed_key = cv.waitKey(0)
            if pressed_key == ord('a') and img_count != 0:
                img_count = img_count - 1
            elif pressed_key == ord('d') and img_count != full_img_count-1:
                img_count = img_count + 1
            elif pressed_key == ord('q'):
                cv.destroyAllWindows()
                break

    def write(self, path: str = "./"):

        np.savetxt(join(path, "T_base_world.csv"), self.T_b_w, delimiter=",")
        np.savetxt(join(path, "T_gripper_camera.csv"), self.T_g_c, delimiter=",")

        quat = Rotation.from_matrix([self.T_g_c[:3, :3]]).as_quat()
        
        np.savetxt(join(path, "T_gripper_camera_quat.csv"), quat, delimiter=",")

    def write_yaml(self, path: str = "./"):

        T_g_c_quat = Rotation.from_matrix(self.T_g_c[:3, :3]).as_quat()
        T_b_w_quat = Rotation.from_matrix(self.T_b_w[:3, :3]).as_quat()

        intrinsics = {
            'camera_mount_to_camera': {
                'x': float(self.T_g_c[0][3]),
                'y': float(self.T_g_c[1][3]),
                'z': float(self.T_g_c[2][3]),
                'qx': float(T_g_c_quat[0]),
                'qy': float(T_g_c_quat[1]),
                'qz': float(T_g_c_quat[2]),
                'qw': float(T_g_c_quat[3]),
            },
            'target_mount_to_target': {
                'x': float(self.T_b_w[0][3]),
                'y': float(self.T_b_w[1][3]),
                'z': float(self.T_b_w[2][3]),
                'qx': float(T_b_w_quat[0]),
                'qy': float(T_b_w_quat[1]),
                'qz': float(T_b_w_quat[2]),
                'qw': float(T_b_w_quat[3]),
            }
        }

        with open(join(path, 'apriltag_calib.yaml'), 'w') as f:
            yaml.dump(intrinsics, f, default_flow_style=False)

    def get_calib(self):

        R_c_w, t_c_w = Tseq_to_Rtseq(self.camera_extrinsics, invert=False)
        R_g_b, t_g_b = Tseq_to_Rtseq(self.gripper_poses, invert=False)


        R_w_b, t_w_b, R_c_g, t_c_g = cv.calibrateRobotWorldHandEye(
            R_c_w,
            t_c_w,
            R_g_b,
            t_g_b,
            cv.CALIB_ROBOT_WORLD_HAND_EYE_LI
        )

        self.T_b_w = np.linalg.inv(Rt_to_T(R_w_b, t_w_b))
        self.T_g_c = np.linalg.inv(Rt_to_T(R_c_g, t_c_g))

        print(Transform(self.T_b_w))
        print(Transform(self.T_g_c))

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        prog="apriltag_handeye",
        usage="apriltag_handeye.py [--dir DIR --shape SHAPE --scale SCALE]",
    )

    parser.add_argument(
        "--dir",
        help="recorded data location",
        default="recordings/2025-09-16-18-27-11",
        # default="recordings/25_06_06"
        # default="recordings/2025-07-03-11-24-12" # mocap rosbag
        # default="/home/gustavskrasnikovs/repos/off_shute/data/2_06_2026_1"
        # default="/home/gustavskrasnikovs/repos/off_shute/data/25_05_2026_2"
    )

    parser.add_argument(
        "--shape",
        help="marker corner shape, distance one apriltag to next",
        # default="shape_apriltag.csv"
        default="shape_apriltags.csv"
    )

    parser.add_argument(
        "--scale",
        help="distance from each corner",
        default="1"
    )

    args = parser.parse_args()

    tag_shape = np.loadtxt(args.shape, delimiter=',')

    heds = HandEyeDataset(args.dir, float(args.scale), tag_shape, robot_is_inverted = False)
    heds.get_calib()
    heds.show()
    heds.draw_img()
    heds.show_img()
    heds.write_yaml(args.dir)