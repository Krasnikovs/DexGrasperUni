import rclpy
from rclpy.node import Node

import sys
import numpy as np
from scipy.spatial.transform import Rotation
import open3d as o3d

from typing import overload

from tf2_ros import TransformListener, TransformBroadcaster, Buffer
from geometry_msgs.msg import TransformStamped, Vector3, Quaternion
from sensor_msgs.msg import PointCloud2, PointField, JointState
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, PointCloud2, PointField, JointState
from sensor_msgs.msg import CameraInfo

from tf2_ros import TransformListener, Buffer

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
# from cv_bridge import CvBridge

import threading

cv_type_mappings = {
	"rgb8":    (np.uint8,  3),
	"rgba8":   (np.uint8,  4),
	"rgb16":   (np.uint16, 3),
	"rgba16":  (np.uint16, 4),
	"bgr8":    (np.uint8,  3),
	"bgra8":   (np.uint8,  4),
	"bgr16":   (np.uint16, 3),
	"bgra16":  (np.uint16, 4),
	"mono8":   (np.uint8,  1),
	"mono16":  (np.uint16, 1),
	
	"bayer_rggb8":	(np.uint8,  1),
	"bayer_bggr8":	(np.uint8,  1),
	"bayer_gbrg8":	(np.uint8,  1),
	"bayer_grbg8":	(np.uint8,  1),
	"bayer_rggb16":	(np.uint16, 1),
	"bayer_bggr16":	(np.uint16, 1),
	"bayer_gbrg16":	(np.uint16, 1),
	"bayer_grbg16":	(np.uint16, 1),

	"8UC1":    (np.uint8,   1),
	"8UC2":    (np.uint8,   2),
	"8UC3":    (np.uint8,   3),
	"8UC4":    (np.uint8,   4),
	"8SC1":    (np.int8,    1),
	"8SC2":    (np.int8,    2),
	"8SC3":    (np.int8,    3),
	"8SC4":    (np.int8,    4),
	"16UC1":   (np.uint16,   1),
	"16UC2":   (np.uint16,   2),
	"16UC3":   (np.uint16,   3),
	"16UC4":   (np.uint16,   4),
	"16SC1":   (np.int16,  1),
	"16SC2":   (np.int16,  2),
	"16SC3":   (np.int16,  3),
	"16SC4":   (np.int16,  4),
	"32SC1":   (np.int32,   1),
	"32SC2":   (np.int32,   2),
	"32SC3":   (np.int32,   3),
	"32SC4":   (np.int32,   4),
	"32FC1":   (np.float32, 1),
	"32FC2":   (np.float32, 2),
	"32FC3":   (np.float32, 3),
	"32FC4":   (np.float32, 4),
	"64FC1":   (np.float64, 1),
	"64FC2":   (np.float64, 2),
	"64FC3":   (np.float64, 3),
	"64FC4":   (np.float64, 4)
}

type_mappings = [(PointField.INT8, np.dtype('int8')), (PointField.UINT8, np.dtype('uint8')), (PointField.INT16, np.dtype('int16')),
            (PointField.UINT16, np.dtype('uint16')), (PointField.INT32, np.dtype('int32')), (PointField.UINT32, np.dtype('uint32')),
            (PointField.FLOAT32, np.dtype('float32')), (PointField.FLOAT64, np.dtype('float64'))]

nptype_to_pftype = dict((nptype, pftype) for pftype, nptype in type_mappings)
pftype_to_nptype = dict((pftype, nptype) for pftype, nptype in type_mappings)

def dtype_to_fields(dtype) -> list[PointField]:
    '''Convert a numpy record datatype into a list of PointFields.
    '''

    fields = []
    field_names = PointField.get_fields_and_field_types().keys()
    for name, values in dtype.fields.items():
        formats, offset = values

        fields.append(PointField(**dict(zip(field_names,[name,offset,nptype_to_pftype[formats.base],formats.shape[0]]))))

    return fields

def pointcloud2_to_ndarray(pcd_msg, stamp=None, frame_id=None):
    '''Converts a numpy record array to a sensor_msgs.msg.PointCloud2.
    '''
    
    dtype_list = []
    names = []
    formats = []
    offset = []
    for field in pcd_msg.fields:
        dtype_list.append((field.name, pftype_to_nptype[field.datatype]))

        names.append(field.name)
        formats.append((pftype_to_nptype[field.datatype], field.count))
        offset.append(field.offset)

    dtype = np.dtype({
        'names': names,
        'formats': formats,
        'offset': offset
    })
    pcd_array = np.fromstring(pcd_msg.data.tobytes(), dtype=dtype)

    return pcd_array

def ndarray_to_pointcloud2(arr, stamp=None, frame_id=None, field_values=None) -> PointCloud2:
    '''Converts a numpy record array to a sensor_msgs.msg.PointCloud2.
    '''
    cloud_msg = PointCloud2()

    itemsize = arr.itemsize

    if stamp is not None:
        cloud_msg.header.stamp = stamp
    if frame_id is not None:
        cloud_msg.header.frame_id = frame_id
    cloud_msg.height = 1
    cloud_msg.width = arr.shape[0]
    cloud_msg.fields = dtype_to_fields(arr.dtype)
    cloud_msg.is_bigendian = (
		arr.dtype.byteorder == '>' or 
		arr.dtype.byteorder == '=' and sys.byteorder == 'big'
	)
    cloud_msg.point_step = arr.dtype.flags
    cloud_msg.row_step = arr.dtype.flags * arr.shape[0]
    cloud_msg.is_dense = True
    cloud_msg.data = arr.tobytes()

    return cloud_msg

def ndarray_to_tf2(T: np.ndarray, R: np.ndarray = np.array([0., 0., 0., 1.])) -> TransformStamped:
        tf = TransformStamped()

        if T.shape == (4,4):
            translate = T[:3, 3].squeeze()
            quaternion = Rotation.from_matrix(T[:3,:3]).as_quat()
        else:
            translate = T.squeeze()
            quaternion = R.squeeze()

        tf.header.stamp = rclpy.time.Time().to_msg()
        tf.transform.translation = Vector3(**dict(zip(['x', 'y', 'z'], translate))) 
        tf.transform.rotation = Quaternion(**dict(zip(['x', 'y', 'z', 'w'], quaternion)))
        
        return tf

def tf2_to_ndarray(tf):
    
    trans = np.array([[
        tf.transform.translation.x,
        tf.transform.translation.y,
        tf.transform.translation.z
    ]])

    rot = np.array([
        tf.transform.rotation.x,
        tf.transform.rotation.y,
        tf.transform.rotation.z,
        tf.transform.rotation.w
    ])

    T = np.identity(4)
    T[:3,:3] = Rotation.from_quat(rot).as_matrix()
    T[:3,3:] = trans.T

    return T

def imgmsg_to_ndarray(msg):
	if not msg.encoding in cv_type_mappings:
		raise TypeError('Unrecognized encoding {}'.format(msg.encoding))
	
	dtype_class, channels = cv_type_mappings[msg.encoding]
	dtype = np.dtype(dtype_class)
	dtype = dtype.newbyteorder('>' if msg.is_bigendian else '<')
	shape = (msg.height, msg.width, channels)

	data = np.fromstring(msg.data.tobytes(), dtype=dtype).reshape(shape)
	data.strides = (
		msg.step,
		dtype.itemsize * channels,
		dtype.itemsize
	)

	if channels == 1:
		data = data[...,0]
	return data

class ImageSubscriber:
    def __init__(self, node: Node, image_topic: str, info_topic: str = None):

        # self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_msg = None

        self.latest_info_msg = None

        self.img_sub = node.create_subscription(
            Image,
            image_topic,
            self.listener_callback,
            10)
        
        self.info_sub = None
        if not info_topic is None:
            self.info_sub = node.create_subscription(
                CameraInfo,
                info_topic,
                self.info_listener_callback,
                10)

    def listener_callback(self, msg):

        frame = imgmsg_to_ndarray(msg)
        with self.lock:
            self.latest_frame = frame
            self.latest_msg = msg

    def info_listener_callback(self, msg):
        self.latest_info_msg = msg

class PCDSubscriber:
    def __init__(self, node: Node, topic: str):

        self.latest_cloud = None

        self.subscription = node.create_subscription(
            PointCloud2,
            topic,
            self.listener_callback,
            10)

    def listener_callback(self, msg):

        self.latest_cloud = msg

class TFSubscriber:
    def __init__(self, node: Node):

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)

    def read_tf(self, source_frame, target_frame):
        try:
            tf = self.tf_buffer.lookup_transform(
                target_frame=target_frame,
                source_frame=source_frame,
                time=rclpy.time.Time()
            )

            return tf

        except Exception as e:
            print(f"TF not available: {e}")
            return None

class JointStateSubscriber:
    def __init__(self, node: Node, topic):
        self.latest_msg = None
        
        self.pose_pub = node.create_subscription(
            JointState,
            topic,
            self.callback,
            10
        )

    def callback(self, msg):

        self.latest_msg = msg

class JointStatePublisher:
    def __init__(self, node: Node, topic):
        self.pose_pub = node.create_publisher(
            JointState,
            topic,
            10
        )

    def callback(self, joint_names, joint_values):
        msg = JointState()
        msg.name = joint_names
        msg.position = joint_values.flatten().tolist()
        self.pose_pub.publish(msg)

class TFPublisher:
    def __init__(self, node: Node):
        
        self.tf_talker = TransformBroadcaster(node)

    def write_tf(self, source_frame, target_frame, tf):
        
        if not isinstance(tf, TransformStamped):
            tf = ndarray_to_tf2(tf)

        tf.header.frame_id = source_frame
        tf.child_frame_id = target_frame
        
        self.tf_talker.sendTransform(
            tf
        )

class PCDPublisher:
    def __init__(self, node: Node, pcd_topic):
        
        self.pose_pub = node.create_publisher(
            PointCloud2,
            pcd_topic, 
            10
        )

    def callback(self, data: np.ndarray | PointCloud2, frame: str = 'world'):
        if isinstance(data, np.ndarray):
            field_names = ['x', 'y', 'z']
            msg = ndarray_to_pointcloud2(data, stamp=rclpy.time.Time().to_msg(), frame_id=frame)
        elif isinstance(data, o3d.geometry.PointCloud):
            field_names = ['xyz']
            pts = np.expand_dims(data.points,axis=1).astype(np.float32)
            formats = [(pts.dtype, pts.shape[-1])]

            if data.has_normals():
                field_names += ['normals']
                normals = np.expand_dims(data.normals,axis=1).astype(np.float32)
                pts = np.concat([pts, normals], axis=1)
                formats.append((normals.dtype, normals.shape[-1]))
            if data.has_colors():
                field_names += ['colors']
                colors = np.expand_dims(data.colors,axis=1)
                pts = np.concat([pts, colors], axis=1)
                formats.append((colors.dtype, colors.shape[-1]))
            
            pts = list(map(tuple,pts))
            _dtype = np.dtype(list(zip(field_names, formats)), align=True)
            arr = np.array(pts, dtype=_dtype)
            
            msg = ndarray_to_pointcloud2(
                arr,
                rclpy.time.Time().to_msg(),
                frame
            )
        else:
            msg = data
        self.pose_pub.publish(msg)