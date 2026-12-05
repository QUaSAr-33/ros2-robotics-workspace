import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo

from cv_bridge import CvBridge

from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

import cv2
import time



class PreProcessNode(Node):
    def __init__(self):
        super().__init__('preprocess_node')

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,history=HistoryPolicy.KEEP_LAST,depth=10)


        self.bgr_sub = self.create_subscription(Image,'/camera/image_raw',self.image_callback,qos)
        self.info_sub = self.create_subscription(CameraInfo,'/camera/camera_info',self.debug_callback,qos)
        self.gry_pub = self.create_publisher(Image,'/camera/image_gray',qos)
        self.debug_pub = self.create_publisher(Image,'/camera/image_debug',qos)
        self.bridge = CvBridge()

        self.img_msg = Image()
        self.info_msg = CameraInfo()

        



    def image_callback(self,img_msg):
        img_msg = self.bridge.imgmsg_to_cv2(img_msg,desired_encoding='bgr8')
        
    


