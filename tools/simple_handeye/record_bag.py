from cv_bridge import CvBridge
import cv_bridge

from os.path import isdir, split
from os import makedirs
from shutil import rmtree
import yaml
import cv2 as cv

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo

from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from typing import Dict, AnyStr, Any, Callable
from os.path import exists, isdir
from os import makedirs, remove, getenv
from pathlib import Path
from shutil import rmtree
from contextlib import ExitStack
from functools import partial

from rosbags.rosbag1 import Writer as Writer1
from rosbags.rosbag2 import Writer as Writer2
from rosbags.typesys import Stores, get_typestore

import threading
import argparse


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

        with self.lock:
            self.latest_msg = msg

    def get_img(self):
        return self.latest_msg

    def info_listener_callback(self, msg):
        self.cam_info = msg

    def get_cam_info(self):
        return self.cam_info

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

        self.msgs = {
            "sensor_msgs/msg/Image": self.img_node.get_img,
            # "sensor_msgs/msg/CompressedImage": user_node.img_node.get_img,
            "sensor_msgs/msg/CameraInfo": self.img_node.get_cam_info,
            "geometry_msgs/msg/TransformStamped": self.tf_node.read_tf
        }

def stamp_to_int(stamp) -> int:
    return int(1e9) * stamp.sec + stamp.nanosec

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

    def image_ser(self, image, *args, cvt_color = False, **kwargs):

        mat = self.bridge.imgmsg_to_cv2(image)
        if cvt_color:
            mat = cv.cvtColor(mat, cv.COLOR_BGR2RGB)

        buf = self.serialize_cb(self.bridge.cv2_to_imgmsg(mat))

        reserialized_image = self.deserialize(buf, "sensor_msgs/msg/Image")

        reserialized_image.header = image.header

        return reserialized_image

class SeqCompatWrapper:

    def __init__(self):
        self.seq = 0

    def __call__(self, msg, *args, **kwargs):
        msg.header.seq = msg.header.__dict__.get("seq", self.seq)
        self.seq += 1
        return msg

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
        x.MSGTYPE:x for x in (
        )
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
            
class Encoder(RosbagsWrapper):

    writers = {
        "humble": Writer2,
        "noetic": Writer1
    }

    compat_wrapper_constructors = {
        "noetic": SeqCompatWrapper,
        "humble": lambda : (lambda m: m)
    }

    converters = {
        ("sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image"): NativeConversions.lazy_get("image_decompressor"),
        ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"): NativeConversions.lazy_get("image_compressor")
    }

    def __init__(self, config: Dict[AnyStr, Any]):
        super().__init__(config)
        self.serdes_mode = self.cb_type[config["distro_dst"]]
        self.typestore = get_typestore(self.typestores[config["distro_dst"]])
        self.cb_ser = self.typestore.serialize_cdr if self.serdes_mode == "cdr" else self.typestore.serialize_ros1
        self.topic_converters = {}
        self.topic_wrappers = {}
        self.topic_kwargs = {}

    def __enter__(self):
        
        writer_t = self.writers[self.config["distro_dst"]]
        writer_version = self.config.get("writer_version_ros2", 8)

        # Rosbags has added a backwards-incompatible version 9 writer (jazzy+ has a new bag format)
        constructor = writer_t if writer_t is Writer1 else partial(writer_t, version=writer_version)

        self._writer = constructor(self.config["output_path"])

        self.context_stack = ExitStack()
        self.writer_handle = self.context_stack.enter_context(self._writer)
        self._set_w_connections()

        return self
    
    def writer(self) -> Writer1 | Writer2:
        return self.writer_handle
    
    def _set_w_connections(self):

        self.wcon = {}

        for topic, topic_conf in self.topics.items():

            output_topic = topic_conf["output_topic"]
            input_msgtype =  topic_conf["msgtype"]
            output_msgtype = topic_conf.get("msgtype_out", input_msgtype)

            converter = self.converters[(input_msgtype, output_msgtype)] if output_msgtype != input_msgtype else lambda m, *_, **__: m
            compat_wrapper = self.compat_wrapper_constructors[self.config["distro_dst"]]()

            self.topic_converters[topic] = converter
            self.topic_wrappers[topic] = compat_wrapper
            self.topic_kwargs[topic] = topic_conf
            
            wcon = self.writer().add_connection(output_topic, output_msgtype, typestore=self.typestore)
            self.wcon[topic] = wcon

            self.update_typestore(wcon.msgtype)
    
    def convert_msg(self, msg, topic):
        conv = self.topic_converters[topic]
        wrp = self.topic_wrappers[topic]
        kwargs = self.topic_kwargs[topic]
        return wrp(conv(msg, **kwargs)), self.wcon[topic].msgtype
    
    def writable_msgtype(self, topic):
        return self.wcon[topic].msgtype

    def conn(self):
        return self.wcon
        
    def serialize(self, msg_obj, msg_type):
        return self.cb_ser(msg_obj, msg_type)

class DurationRange:

    def __init__(self, config: Dict[AnyStr, Any]):
        
        self.seconds_start = 0
        self.seconds_stop =  None
        self.seconds_split =  None
        self.seconds_split_next =  None
        self.stamp_bag_start = None

        if "start_s" in config:
            self.seconds_start = max(float(config["start_s"]), 0)
        
        if "duration_s" in config:
            self.seconds_stop = float(config["duration_s"]) + self.seconds_start

        if "split_s" in config:
            self.seconds_split = float(config["split_s"])
            self.seconds_split_next = self.seconds_split + self.seconds_start
    
    def seconds_offset(self, stamp_ns: int) -> float:
        
        if self.stamp_bag_start is None:
            self.stamp_bag_start = stamp_ns
        
        return float( stamp_ns - self.stamp_bag_start ) / 1e9 

    def before(self, stamp_ns: int) -> bool:
        return self.seconds_offset(stamp_ns) < self.seconds_start

    def after(self, stamp_ns: int) -> bool:
        return self.seconds_stop and self.seconds_offset(stamp_ns) > self.seconds_stop
    
    def split(self, stamp_ns: int) -> bool:
        should_split = self.seconds_split_next and self.seconds_offset(stamp_ns) > self.seconds_split_next
        if should_split:
            self.seconds_split_next += self.seconds_split
        return should_split

if __name__ == "__main__":

    default_script_location = Path(__file__)
    default_config_location = default_script_location.parent.parent / "config"

    parser = argparse.ArgumentParser(
        prog="bag_record_test",
        usage="bag_record_test.py [--config <path to config>]",
    )

    parser.add_argument(
        "--config",
        help="path to config.yaml with conversion params",
        default=str( default_config_location / "convert_to_bag.yaml" )
    )

    parser.add_argument(
        "--rawdata",
        help="string containing configuration in yaml format",
        default=None
    )

    args = parser.parse_args()

    if args.rawdata:
        config = yaml.safe_load(args.rawdata)
    elif args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        raise FileNotFoundError(f"Config not provided. Args: {args}")

    rclpy.init()

    tf_node = TFSubscriberNode(
        source_frame=config["topics"]["/tf"]['source_frame'],
        target_frame=config["topics"]["/tf"]['target_frame'],
        node_name='tf_reader'
    )

    img_node = ImageSubscriberNode(
        image_topic=config["topics"]["/image"]["output_topic"],
        info_topic=config["topics"]["/camera_info"]["output_topic"],
        node_name='img_subscriber'
    )

    user_node = UserNode(
        save_path=config["output_path"],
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
        with Encoder(config) as ec:
            writer = ec.writer()
            nc = NativeConversions()
            stamp = 0
            last_img_msg = []
            while rclpy.ok():
                with img_node.lock:
                    if img_node.latest_msg == last_img_msg:
                        continue
                    else:
                        last_img_msg = img_node.latest_msg

                for topic in ec.conn():
                    if ec.conn()[topic][2] in user_node.msgs:
                        msg = user_node.msgs[ec.conn()[topic][2]]()
                        if msg is not None:

                            stamp = stamp_to_int(msg.header.stamp)

                            msg = nc.image_ser(image=msg) if "sensor_msgs/msg/Image" == ec.conn()[topic][2] else msg
                            converted_msg, converted_msgtype = ec.convert_msg(msg, topic)
                            reserialized = ec.serialize(converted_msg, converted_msgtype)

                            print(f"[{stamp}] writing {converted_msgtype}")

                            writer.write(ec.conn()[topic], stamp, reserialized)
    except KeyboardInterrupt:
        pass
    
    rclpy.shutdown()
    executor_thread.join()