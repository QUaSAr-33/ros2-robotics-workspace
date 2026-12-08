import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import Image


class DetectionNode(Node):
    """Detects red target centroid and publishes geometry_msgs/Point on /object/position."""

    def __init__(self):
        super().__init__('detection_node')
        self.declare_parameter('visualize', False)
        self.declare_parameter('min_area', 80.0)
        self.visualize = bool(self.get_parameter('visualize').value)
        self.min_area = float(self.get_parameter('min_area').value)

        self.subscription = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        self.publisher = self.create_publisher(Point, '/object/position', 10)
        self.debug_pub = self.create_publisher(Image, '/detection/debug_image', 10)
        self.bridge = CvBridge()
        self.get_logger().info('Motion Prediction detection_node started.')

    def image_callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8').copy()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= self.min_area:
                moments = cv2.moments(largest)
                if moments['m00'] != 0:
                    cx = float(moments['m10'] / moments['m00'])
                    cy = float(moments['m01'] / moments['m00'])
                    self.publisher.publish(Point(x=cx, y=cy, z=0.0))
                    cv2.circle(frame, (int(cx), int(cy)), 6, (0, 255, 0), -1)

        if self.debug_pub.get_subscription_count() > 0:
            dbg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            dbg.header = msg.header
            self.debug_pub.publish(dbg)

        if self.visualize:
            try:
                cv2.imshow('Detection', frame)
                cv2.waitKey(1)
            except Exception:
                self.visualize = False

    def destroy_node(self):
        if self.visualize:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
