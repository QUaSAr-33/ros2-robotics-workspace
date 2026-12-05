import rclpy

from rclpy.node import Node

from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped

from cv_bridge import CvBridge
import cv2
import numpy as np


class BallDetector(Node):

    def __init__(self):

        super().__init__('ball_detector')

        self.bridge = CvBridge()

        self.declare_parameter('plate_width_m', 0.30)
        self.declare_parameter('plate_height_m', 0.30)

        self.declare_parameter('lower_h', 0)
        self.declare_parameter('upper_h', 10)

        self.declare_parameter('lower_s', 120)
        self.declare_parameter('upper_s', 255)

        self.declare_parameter('lower_v', 70)
        self.declare_parameter('upper_v', 255)
        self.lower_h = self.get_parameter('lower_h').value
        self.upper_h = self.get_parameter('upper_h').value

        self.lower_s = self.get_parameter('lower_s').value
        self.upper_s = self.get_parameter('upper_s').value

        self.lower_v = self.get_parameter('lower_v').value
        self.upper_v = self.get_parameter('upper_v').value

        self.plate_width = self.get_parameter('plate_width_m').value
        self.plate_height = self.get_parameter('plate_height_m').value

        self.position_pub = self.create_publisher(
            PointStamped,
            '/ball_position',
            10
        )

        self.image_sub = self.create_subscription(
            Image,
            '/image_raw',
            self.image_callback,
            10
        )

        self.get_logger().info('Ball Detector Started')

    def image_callback(self, msg):

        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='bgr8'
        )
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        lower = np.array([
            self.lower_h,
            self.lower_s,
            self.lower_v
        ])

        upper = np.array([
            self.upper_h,
            self.upper_s,
            self.upper_v
        ])

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return
        largest = max(
            contours,
            key=cv2.contourArea
        )
        if cv2.contourArea(largest) < 100:
            return
        M = cv2.moments(largest)

        if M['m00'] == 0:
            return

        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        x_m = ((cx / width) - 0.5) * self.plate_width
        y_m = ((cy / height) - 0.5) * self.plate_height




        position = PointStamped()

        position.header = msg.header

        position.point.x = x_m
        position.point.y = y_m
        position.point.z = 0.0

        self.position_pub.publish(position)


def main(args=None):

    rclpy.init(args=args)

    node = BallDetector()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()