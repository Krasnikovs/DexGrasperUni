#!/usr/bin/env python3
import yaml
import numpy as np
import argparse
import cv_bridge
import cv2 as cv

from typing import Dict, AnyStr, Any, Callable, List, Optional
from os.path import exists, isdir
from os import makedirs, remove, getenv
from os.path import join, split
from pathlib import Path
from shutil import rmtree

from contextlib import ExitStack
from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag2 import Reader as Reader2
from rosbags.typesys import Stores, get_typestore, get_types_from_msg, get_types_from_idl

def stamp_to_int(stamp) -> int:
    return int(1e9) * stamp.sec + stamp.nanosec

def save_path(topic_config: Dict, root: str, stamp: int):
    path = join(root, topic_config["path_fstring"].format(stamp))

    dirs = split(path)[0]
    if not exists(dirs):
        makedirs(dirs)
    
    return path

def write_img(msg: object, topic_config: Dict, root: str):

    bridge = cv_bridge.CvBridge()

    stamp = stamp_to_int(msg.header.stamp)

    if msg.__msgtype__ == "sensor_msgs/msg/Image":
        mat = bridge.imgmsg_to_cv2(msg)
    elif msg.__msgtype__ == "sensor_msgs/msg/CompressedImage":
        mat = bridge.compressed_imgmsg_to_cv2(msg)
    else:
        raise NotImplementedError(f"Message of ros type {msg.__msgtype__} not implemented!")
    
    path = save_path(topic_config, root, stamp)

    if "resize_fx_fy" in topic_config:
        f = float(topic_config["resize_fx_fy"])
        mat = cv.resize(mat, None, None, fx=f, fy=f)
        print(f"[{stamp:018d}] (write_img) writing Image [scale={f}] to {path}")
    else:
        print(f"[{stamp:018d}] (write_img) writing Image to {path}")

    cv.imwrite(path, mat)

def write_pose(msg: object, topic_config: Dict, root: str):

    stamp = stamp_to_int(msg.header.stamp)
    path = save_path(topic_config, root, stamp)

    if msg.__msgtype__ == "geometry_msgs/msg/PoseStamped":
        position = msg.pose.position
        orientation = msg.pose.orientation
    elif msg.__msgtype__ == "nav_msgs/msg/Odometry":
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
    elif msg.__msgtype__ == "geometry_msgs/msg/TransformStamped":
        position = msg.transform.translation
        orientation = msg.transform.rotation
    else:
        raise NotImplementedError(f"Message of ros type {msg.__msgtype__} not implemented! Add path to position and orientation.")

    print(f"[{stamp:018d}] (write_pose) writing Pose to {path}")

    transform_dict = {
        'x': float(position.x),
        'y': float(position.y),
        'z': float(position.z),
        'qx': float(orientation.x),
        'qy': float(orientation.y),
        'qz': float(orientation.z),
        'qw': float(orientation.w)
    }

    with open(path, 'w') as yaml_file:
        yaml.dump(transform_dict, yaml_file, default_flow_style=False)

class CameraInfoWriter:

    def __init__(self):
        self.written = set()

    def write_camerainfo(self, msg: object, topic_config: Dict, root: str):

        filename = topic_config["path_fstring"]

        if not filename in self.written:

            self.written.add(filename)
            stamp = stamp_to_int(msg.header.stamp)

            D = getattr(msg, "D", getattr(msg, "d", np.array([])))
            K = getattr(msg, "K", getattr(msg, "k", np.array([])))
            # camera_info = {
            #     "model": msg.distortion_model,
            #     "D": D.tolist(),
            #     "K": K.tolist(),
            #     "resolution": [msg.width, msg.height]
            # }
            intrinsics = {
                'intrinsics': {
                    'fx': float(K[0]),
                    'fy': float(K[5]),
                    'cx': float(K[2]),
                    'cy': float(K[6]),
                },
                'distortion': {
                    'k1': float(D[0]),
                    'k2': float(D[1]),
                    't1': float(D[2]),
                    't2': float(D[3]),
                    'k3': float(D[4]),
                },
                'camera_info': {
                    "model": msg.distortion_model,
                    "D": D.tolist(),
                    "K": K.tolist(),
                    "resolution": [msg.width, msg.height]
                }
            }

            path = join(root, filename)
            print(f"[{stamp:018d}] (write_camerainfo) Writing to {path}")

            with open(path, "w") as f:
                yaml.safe_dump(intrinsics, f)
            
class NativeConversions:

    def __init__(self):
        
        distro = getenv("ROS_DISTRO")
        version = int(getenv("ROS_VERSION"))
        typestore = get_typestore(getattr(Stores, f"ros{version}_{distro}".upper()))

        self.deserialize = typestore.deserialize_ros1 if version == 1 else typestore.deserialize_cdr
        self.bridge = cv_bridge.CvBridge()

        if version == 2:

            from rclpy.serialization import serialize_message
            self.serialize_cb = lambda m: serialize_message(m)

        elif version == 1:

            from io import BytesIO

            def __serializer(msg):
                b = BytesIO()
                msg.serialize(b)
                return b.getvalue()

            self.serialize_cb = __serializer

    @classmethod
    def lazy_get(cls, attr: str):
        """
        Do not attempt to instantiate the class unless required.
        Return a method bound to an instance
        """
        return getattr(cls(), attr)

    def image_decompressor(self, compressed_image, *args, cvt_color = False, **kwargs):

        mat = self.bridge.compressed_imgmsg_to_cv2(compressed_image)
        if cvt_color:
            mat = cv.cvtColor(mat, cv.COLOR_BGR2RGB)

        buf = self.serialize_cb(self.bridge.cv2_to_imgmsg(mat))
        
        image = self.deserialize(buf, "sensor_msgs/msg/Image")

        image.header = compressed_image.header

        return image

    def image_compressor(self, image, *args, cvt_color = False, **kwargs):

        mat = self.bridge.imgmsg_to_cv2(image)
        if cvt_color:
            mat = cv.cvtColor(mat, cv.COLOR_BGR2RGB)

        buf = self.serialize_cb(self.bridge.cv2_to_compressed_imgmsg(mat))

        compressed_image = self.deserialize(buf, "sensor_msgs/msg/CompressedImage")

        compressed_image.header = image.header

        return compressed_image

class SeqCompatWrapper:

    def __init__(self):
        self.seq = 0

    def __call__(self, msg, *args, **kwargs):
        msg.header.seq = msg.header.__dict__.get("seq", self.seq)
        self.seq += 1
        return msg

class MessageSerDes:

    def __init__(self, 
                 msgtype: Optional[str] = None, 
                 serdes_mode: Optional[str] = None, 
                 idl: Optional[str] = None, 
                 msg: Optional[str] = None, 
                 prepend: List = []):

        self.add_types = {}

        for _t in prepend:
            self.add_types.update(_t.add_types)

        if serdes_mode == "cdr":
            idl = self.IDL if hasattr(self, "IDL") else idl
            self.add_types.update(get_types_from_idl(idl))
        elif serdes_mode == "ros1":
            msg = self.MSG if hasattr(self, "MSG") else msg
            msgtype = self.MSGTYPE if hasattr(self, "MSGTYPE") else msgtype
            self.add_types.update(get_types_from_msg(msg, msgtype))
        else:
            raise NotImplementedError("Only cdr and ros1 supported")
            
class NumpyWriter:

    msg_type_handlers = {
        "sensor_msgs/msg/Image": write_img,
        "sensor_msgs/msg/CompressedImage": write_img,
        "geometry_msgs/msg/PoseStamped": write_pose,
        "nav_msgs/msg/Odometry": write_pose,
        "sensor_msgs/msg/CameraInfo": CameraInfoWriter().write_camerainfo
    }

    def __init__(self, config: Dict[AnyStr, Any]):

        self.config = config
        self.output_basedir = config["numpy_output_root"]

        if exists(self.output_basedir):
            rmtree(self.output_basedir)
        makedirs(self.output_basedir, exist_ok=True)
        
        self.topics = {}
        for k,v in self.config["topics"].items():
            if v["numpy_include"]:
                self.topics[k] = v

    def write_message(self, msg: object, msgtype: str, topic: str):
        self.msg_type_handlers[msgtype](msg, self.topics[topic], self.output_basedir)

class RosbagsWrapper:

    typestores = {
        "humble": Stores.ROS2_HUMBLE,
        "noetic": Stores.ROS1_NOETIC
    }

    cb_type = {
        "humble": "cdr",
        "noetic": "ros1"
    }

    typestore_extensions = {
        x.MSGTYPE:x for x in ()
    }

    def __init__(self, config: Dict[AnyStr, Any]):
        self.config = config
        self.topics = { k:v for (k,v) in config["topics"].items() }
        self.typestore = None

    def __exit__(self, *_):
        self.context_stack.close()
        return False
    
    def update_typestore(self, msgtype: str):
        if msgtype in self.typestore_extensions:
            ext = self.typestore_extensions.pop(msgtype)(serdes_mode=self.serdes_mode)
            self.typestore.register(ext.add_types)

class Decoder(RosbagsWrapper):

    readers = {
        "humble": Reader2,
        "noetic": Reader1
    }

    def __init__(self, config: Dict[AnyStr, Any]):
        super().__init__(config)
        self.serdes_mode = self.cb_type[config["distro_src"]]
        self.typestore = get_typestore(self.typestores[config["distro_src"]])
        self.cb_des = self.typestore.deserialize_cdr if self.serdes_mode == "cdr" else self.typestore.deserialize_ros1

    def __enter__(self):

        input_path = self.config["input_path"]

        if exists(input_path):
            self._reader = self.readers[self.config["distro_src"]](self.config["input_path"])
        else:
            raise FileNotFoundError(f"input bag not found: {input_path}")
        
        self.context_stack = ExitStack()
        self.reader_handle = self.context_stack.enter_context(self._reader)

        return self

    def reader(self) -> Reader1 | Reader2:
        return self.reader_handle
            
    def writable_connections(self, filter_dict: Dict):
        out = []
        for conn in self.reader().connections:
            if conn.topic in filter_dict:
                self.update_typestore(conn.msgtype)
                out.append(conn)
        return out
    
    def deserialize(self, buffer, msg_type):
        return self.cb_des(buffer, msg_type)

class DurationRange:

    def __init__(self, config: Dict[AnyStr, Any]):
        
        self.seconds_start = 0
        self.next_step = 0
        self.seconds_step =  0
        self.seconds_stop =  None
        self.seconds_split =  None
        self.seconds_split_next =  None
        self.stamp_bag_start = None

        if "start_s" in config:
            self.seconds_start = max(float(config["start_s"]), 0)
        
        if "duration_s" in config:
            self.seconds_stop = float(config["duration_s"]) + self.seconds_start

        if "step_s" in config:
            self.seconds_step = float(config["step_s"])

        if "split_s" in config:
            self.seconds_split = float(config["split_s"])
            self.seconds_split_next = self.seconds_split + self.seconds_start
    
    def seconds_offset(self, stamp_ns: int) -> float:
        
        if self.stamp_bag_start is None:
            self.stamp_bag_start = stamp_ns
        
        return float( stamp_ns - self.stamp_bag_start ) / 1e9 

    def before(self, stamp_ns: int) -> bool:
        return self.seconds_offset(stamp_ns) < self.seconds_start

    def step(self, stamp_ns: int) -> bool:
        if self.next_step <= self.seconds_offset(stamp_ns):
            if self.next_step + 1 > self.seconds_offset(stamp_ns):
                return False
            else:
                self.next_step += (1 + self.seconds_step)
        return self.seconds_step != 0

    def after(self, stamp_ns: int) -> bool:
        return self.seconds_stop and self.seconds_offset(stamp_ns) > self.seconds_stop
    
    def split(self, stamp_ns: int) -> bool:
        should_split = self.seconds_split_next and self.seconds_offset(stamp_ns) > self.seconds_split_next
        if should_split:
            self.seconds_split_next += self.seconds_split
        return should_split

def retain_check_configure(output_key: str):

    def retain_check(f_conf: Callable[[Dict[AnyStr, any]],None]):

        def wrapper(config: Dict[AnyStr, any]) -> None:
            
            output_path = config[output_key]
            output_basedir, _ = split(output_path)

            if exists(output_path):

                if config.get("retain_old", False):
                    print(f"retain old enabled: keeping '{output_path}'")
                    return
                    
                rmtree(output_path) if isdir(output_path) else remove(output_path)

            makedirs(output_basedir, exist_ok=True)

            f_conf(config)

        return wrapper

    return retain_check

@retain_check_configure("numpy_output_root")
def write_calib(config: Dict[AnyStr, Any]):

    with Decoder(config) as dc:

        reader = dc.reader()
        npw = NumpyWriter(config)
        drr = DurationRange(config)

        write_dir = join(
            npw.output_basedir,
            npw.output_basedir.split("/")[-2]+"_{:018d}"
        )
        writable_conns = dc.writable_connections(npw.topics)

        if writable_conns:

            if drr.seconds_split:
                npw.output_basedir = write_dir.format(int(drr.seconds_start*1e9))
                makedirs(npw.output_basedir, exist_ok=True)
            
            wrote_conn = []

            for conn, stamp, buffer in reader.messages(writable_conns):

                if drr.before(stamp):
                    print(f"[{stamp}] skipping before")
                    continue

                if drr.step(stamp):
                    print(f"[{stamp}] skipping")
                    continue

                if drr.after(stamp):
                    print(f"[{stamp}] breaking after")
                    break

                if drr.split(stamp):
                    print(f"[{stamp}] splitting - writing into a new directory")
                    npw.output_basedir = write_dir.format(stamp)
                    makedirs(npw.output_basedir, exist_ok=True)

                print(f"[{stamp}] writing {conn.msgtype}")

                msg_object = dc.deserialize(buffer, conn.msgtype)
                msg_object.header.seq = 0  # ROS2 -> ROS1 conversion support
                npw.write_message(msg_object, conn.msgtype, conn.topic)
        
        else:
            print(f"No writable connections detected!")
            print(npw.topics)

if __name__ == "__main__":

    default_script_location = Path(__file__)
    default_config_location = default_script_location.parent.parent / "config"

    parser = argparse.ArgumentParser(
        prog="get_data_bag",
        usage="get_data_bag.py [--config <path to config>]",
    )

    parser.add_argument(
        "--config",
        help="path to config.yaml with conversion params",
        default=str( default_config_location / "convert_to_files.yaml" )
    )

    args = parser.parse_args()

    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        raise FileNotFoundError(f"Config not provided. Args: {args}")
    
    write_calib(config)