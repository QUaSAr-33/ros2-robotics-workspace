import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class CameraNode(Node):

    def __init__(self):
        super().__init__('camera_node')

        self.declare_parameter('camera_url', 'http://10.42.0.161/capture')
        self.url = self.get_parameter('camera_url').get_parameter_value().string_value

        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)

        self.bridge = CvBridge()

        # Timer → controls FPS (~20 Hz)
        self.timer = self.create_timer(0.05, self.timer_callback)

        self.get_logger().info(f"Camera Node started with URL: {self.url}")

    def timer_callback(self):

        cap = cv2.VideoCapture(self.url)
        ret, frame = cap.read()

        if not ret:
            self.get_logger().warn("Failed to read frame")
            return

        # Optional resize (recommended for speed)
        frame = cv2.resize(frame, (320, 240))

        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        self.publisher_.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()