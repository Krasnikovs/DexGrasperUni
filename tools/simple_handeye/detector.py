import numpy as np
import yaml
import cv2 as cv
from dataclasses import dataclass
try:
    from apriltag import apriltag as atag
except:
    from dt_apriltags import Detector as atag
from os.path import join
from typing import List, Tuple

@dataclass
class Intrinsics:

    K: np.ndarray = np.identity(3)
    D: np.ndarray = np.zeros(5)
    alpha: int = 0
    xi: int = 0
    w: int = -1
    h: int = -1

    @classmethod
    def from_handeye(cls, path: str, w: int = 640, h: int = 480):

        path = join(path, "cal_data.yaml")

        with open(path, "r") as f:
            calib = yaml.safe_load(f)

        camera_model = 'pinhole'
        if 'camera_model' in calib:
            camera_model = calib['camera_model']

        K = np.identity(3)
        K[0,0] = calib["intrinsics"]["fx"]
        K[1,1] = calib["intrinsics"]["fy"]
        K[0,2] = calib["intrinsics"]["cx"]
        K[1,2] = calib["intrinsics"]["cy"]
        D = np.zeros(5)

        if camera_model == 'pinhole' and 'distortion' in calib:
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

    def __init__(self, T_w_cam: np.ndarray, intr: Intrinsics):
        self.T_os_cam = T_w_cam
        self.K = intr.K
        self.D = intr.D
        self.w, self.h = intr.w, intr.h
        self.alpha, self.xi = intr.alpha, intr.xi

@dataclass
class TagParams:
 
    dictionary: str = "tag36h11"
    _corners: np.ndarray = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0]
    ], dtype=float)

    def __init__(self):
        aruco_dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_250)
        arucoParams = cv.aruco.DetectorParameters()
        arucoParams.markerBorderBits = 1
        arucoParams.adaptiveThreshWinSizeStep = 10

        self.detector = cv.aruco.ArucoDetector(aruco_dict, arucoParams)
        self.drawMarkers = cv.aruco.drawDetectedMarkers

    def scale(self, scale: float = 0.159, shape: np.ndarray = _corners):
        self.corners = shape * scale
        return self

class Detector():

    def __init__(self, cam_params: CameraParams, tag_params: TagParams):
        self._det = atag(tag_params.dictionary)
        self._detec = tag_params.detector.detectMarkers
        self._aruco = tag_params.drawMarkers
        self._K = cam_params.K
        self._D = cam_params.D
        self._points = tag_params.corners
    
    def detect(self, mat: np.ndarray):
        
        detections = []

        try:
            _mat = mat if len(mat.shape) == 2 else cv.cvtColor(mat, cv.COLOR_BGR2GRAY)
            detections = self._det.detect(_mat)

        except Exception as e:
            print(f"{e}")

        return detections

    def detect_aruco(self, mat: np.ndarray):
        detections = []

        try:
            _mat = mat if len(mat.shape) == 2 else cv.cvtColor(mat, cv.COLOR_BGR2GRAY)
            corners, ids, rejected = self._detec(_mat)
            detections = corners, ids
        except Exception as e:
            print(e)

        return detections

    def draw_aruco_marker_codes(self, mat: np.ndarray):
        self._aruco()

    def draw_marker_codes(self, mat: np.ndarray):

        detections = self.detect(mat)

        detected_corners = []

        for detection in detections:
            try:
                _id = detection["id"]
                ord_center = detection["center"].astype(int)
                ord_corners = detection["lb-rb-rt-lt"]
            except:
                _id = detection.tag_id
                ord_center = detection.center.astype(int)
                ord_corners = detection.corners

            for corner in ord_corners:
                if len(detected_corners) > 7:
                    break
                detected_corners.append(corner)
                cv.drawMarker(mat, corner.astype(int), color=(0,255,0), markerSize=40, thickness=3)

            cv.putText(mat, f"{_id}", ord_center, cv.FONT_HERSHEY_SIMPLEX, 2.0, (0,255,0), thickness=4)

        return mat, detected_corners

    def pose_points_from_img(self, img: np.ndarray) -> Tuple[bool, np.ndarray, List[np.ndarray]]:
        
        detections = self.detect(img)

        if len(detections) < 1:
            return False, None, None
        
        world_points = []

        for detection in detections:

            image_points = []
            try:
                ord_corners = detection["lb-rb-rt-lt"]
            except:
                ord_corners = detection.corners
            for corner in enumerate(ord_corners):
                image_points.append(corner[-1])

            image_points = np.array(image_points)
            _, r, t = cv.solvePnP(
                self._points.astype(np.float32), 
                image_points.astype(float), 
                self._K, 
                self._D, 
                flags=cv.SOLVEPNP_SQPNP
            )

            T = np.identity(4)
            T[:3,3:] = t
            T[:3,:3] = cv.Rodrigues(r)[0]

            for obj_point in self._points:
                world_points.append(T[:3,:3] @ obj_point + T[:3,3])

        return True, T, world_points

    def m_pose_points_from_img(self, img: np.ndarray) -> Tuple[bool, np.ndarray, List[np.ndarray]]:
        
        detections = self.detect(img)

        if len(detections) < 1:
            return False, None, None
        
        world_points = []

        image_points = []
        for i, detection in enumerate(detections):

            if len(image_points) > 7:
                break

            try:
                ord_corners = detection["lb-rb-rt-lt"]
            except:
                ord_corners = detection.corners

            for corner in enumerate(ord_corners):
                image_points.append(corner[-1])

        if len(image_points) < 7:
            return False, None, None

        image_points = np.array(image_points)
        _, r, t = cv.solvePnP(
            self._points.astype(np.float32), 
            image_points.astype(float), 
            self._K, 
            self._D, 
            flags=cv.SOLVEPNP_SQPNP
        )

        T = np.identity(4)
        T[:3,3:] = t
        T[:3,:3] = cv.Rodrigues(r)[0]

        for obj_point in self._points:
            world_points.append(T[:3,:3] @ obj_point + T[:3,3])

        return True, T, world_points

    def create_multi_tag_shape_from_img(self, img: np.ndarray):
        detections = self.detect(img)

        if len(detections) < 2:
            return False, None

        if len(detections) > 2:
            print('More than two apriltags detected. Not supported currently')
            return False, None

        image_points = []
        for i, detection in enumerate(detections):

            if len(image_points) > 7:
                break

            try:
                ord_corners = detection["lb-rb-rt-lt"]
            except:
                ord_corners = detection.corners

            for corner in enumerate(ord_corners):
                image_points.append(corner[-1])

        image_points = np.array(image_points)
        _, r, t = cv.solvePnP(
            self._points.astype(np.float32), 
            image_points[:4].astype(float), 
            self._K, 
            self._D, 
            flags=cv.SOLVEPNP_SQPNP
        )

        T1 = np.identity(4)
        T1[:3,3:] = t
        T1[:3,:3] = cv.Rodrigues(r)[0]

        _, r, t = cv.solvePnP(
            self._points.astype(np.float32), 
            image_points[4:].astype(float), 
            self._K, 
            self._D, 
            flags=cv.SOLVEPNP_SQPNP
        )

        T2 = np.identity(4)
        T2[:3,3:] = t
        T2[:3,:3] = cv.Rodrigues(r)[0]

        T = np.linalg.inv(T1) @ T2
        second_marker_points = (self._points[:].T+T[:3,3:]).T
        return True, np.concatenate((self._points, second_marker_points))