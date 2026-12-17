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

type_mappings = [(PointField.INT8, np.dtype('int8')), (PointField.UINT8, np.dtype('uint8')), (PointField.INT16, np.dtype('int16')),
            (PointField.UINT16, np.dtype('uint16')), (PointField.INT32, np.dtype('int32')), (PointField.UINT32, np.dtype('uint32')),
            (PointField.FLOAT32, np.dtype('float32')), (PointField.FLOAT64, np.dtype('float64'))]

nptype_to_pftype = dict((nptype, pftype) for pftype, nptype in type_mappings)

def dtype_to_fields(dtype):
    '''Convert a numpy record datatype into a list of PointFields.
    '''
    # datatype=nptype_to_pftype[dtype]

    fields = []
    field_names = PointField.get_fields_and_field_types().keys()
    for name, values in dtype.fields.items():
        formats, offset = values

        fields.append(PointField(**dict(zip(field_names,[name,offset,nptype_to_pftype[formats.base],formats.shape[0]]))))

    # fields = [PointField(name='x', offset=0, datatype=datatype, count=1),
    #       PointField(name='y', offset=4, datatype=datatype, count=1),
    #       PointField(name='z', offset=8, datatype=datatype, count=1),
          
    #     #   PointField(name='x_norm', offset=12, datatype=datatype, count=1),
    #     #   PointField(name='y_norm', offset=16, datatype=datatype, count=1),
    #     #   PointField(name='z_norm', offset=20, datatype=datatype, count=1)
    #       ]
    
    return fields

def ndarray_to_pointcloud2(arr, stamp=None, frame_id=None, field_values=None):
    '''Converts a numpy record array to a sensor_msgs.msg.PointCloud2.
    '''
    # cloud_arr = cloud_arr.astype(np.float32)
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

class JointStatePublisher:
    def __init__(self, node: Node, topic):
        self.pose_pub = node.create_publisher(
            JointState,
            topic,
            10
        )

    def callback(self, names, data):
        msg = JointState()
        msg.name = names
        msg._position = data.flatten()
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
        
            # datatypes = [nptype_to_pftype[pts.dtype]]*len(field_names)
            # datatypes = [pts.dtype]*len(field_names)
            # counts = np.ones(len(field_names))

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