import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

class ContourNode(Node):
    def __init__(self):
        super().__init__('contour_node')
        self.declare_parameter('visualize', True)
        self.visualize = self.get_parameter('visualize').value
        self.subscription = self.create_subscription(
            Image,
            'camera/image',
            self.image_callback,
            10)
        self.publisher_ = self.create_publisher(Image, 'contour/image', 10)
        self.bridge = CvBridge()

        if self.visualize:
            cv2.namedWindow('Contour Detection', cv2.WINDOW_NORMAL)

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Failed to convert image: {e}')
            return

        # Convert to grayscale
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Apply Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Draw contours on the original image
        contour_image = cv_image.copy()
        cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)

        # Visualize if enabled
        if self.visualize:
            cv2.imshow('Contour Detection', contour_image)
            cv2.waitKey(1)

        # Convert back to ROS Image message
        try:
            contour_msg = self.bridge.cv2_to_imgmsg(contour_image, encoding='bgr8')
            self.publisher_.publish(contour_msg)
        except Exception as e:
            self.get_logger().error(f'Failed to publish image: {e}')

def main(args=None) -> None:
    """Initialize and run the contour detection node."""
    rclpy.init(args=args)
    contour_node = ContourNode()
    rclpy.spin(contour_node)
    contour_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()#</content>
#parameter name="filePath">/home/admirer/ros2_ws/src/suspension_system/suspension_system/contour_node.py
