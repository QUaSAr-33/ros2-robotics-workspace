import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image


class PreProcessNode(Node):
    """Performs grayscale conversion, CLAHE enhancement, blurring, Canny edges, and motion diff."""

    def __init__(self):
        super().__init__('preprocess_node')

        self.declare_parameter('clahe_clip', 2.0)
        self.declare_parameter('blur_kernel', 5)
        self.declare_parameter('canny_low', 50)
        self.declare_parameter('canny_high', 150)

        clip = float(self.get_parameter('clahe_clip').value)
        k = int(self.get_parameter('blur_kernel').value)
        self.blur_k = k if k % 2 == 1 else k + 1
        self.canny_low = int(self.get_parameter('canny_low').value)
        self.canny_high = int(self.get_parameter('canny_high').value)

        self.clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        self.bridge = CvBridge()
        self.prev_gray = None
        self.camera_info = None
        self.frame_count = 0
        self.last_diag = time.monotonic()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.bgr_sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, qos)
        self.info_sub = self.create_subscription(CameraInfo, '/camera/camera_info', self.info_callback, qos)

        self.gry_pub = self.create_publisher(Image, '/camera/image_gray', qos)
        self.edge_pub = self.create_publisher(Image, '/camera/edges', qos)
        self.motion_pub = self.create_publisher(Image, '/camera/motion_mask', qos)
        self.debug_pub = self.create_publisher(Image, '/camera/image_debug', qos)

        self.get_logger().info('PreProcessNode started.')

    def info_callback(self, msg: CameraInfo):
        self.camera_info = msg

    def image_callback(self, img_msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warning(f'CvBridge error: {exc}')
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.blur_k, self.blur_k), 0)
        enhanced = self.clahe.apply(blurred)
        edges = cv2.Canny(enhanced, self.canny_low, self.canny_high)

        if self.prev_gray is None or self.prev_gray.shape != enhanced.shape:
            motion = np.zeros_like(enhanced)
        else:
            diff = cv2.absdiff(enhanced, self.prev_gray)
            _, motion = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        self.prev_gray = enhanced.copy()

        gray_msg = self.bridge.cv2_to_imgmsg(enhanced, encoding='mono8')
        gray_msg.header = img_msg.header
        self.gry_pub.publish(gray_msg)

        edge_msg = self.bridge.cv2_to_imgmsg(edges, encoding='mono8')
        edge_msg.header = img_msg.header
        self.edge_pub.publish(edge_msg)

        motion_msg = self.bridge.cv2_to_imgmsg(motion, encoding='mono8')
        motion_msg.header = img_msg.header
        self.motion_pub.publish(motion_msg)

        if self.debug_pub.get_subscription_count() > 0:
            edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            debug = np.hstack([cv2.resize(frame, (320, 240)), cv2.resize(edge_bgr, (320, 240))])
            dbg_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            dbg_msg.header = img_msg.header
            self.debug_pub.publish(dbg_msg)

        self.frame_count += 1
        now = time.monotonic()
        if now - self.last_diag >= 2.0:
            fps = self.frame_count / (now - self.last_diag)
            self.get_logger().debug(f'PreProcess FPS: {fps:.1f}')
            self.frame_count = 0
            self.last_diag = now


def main(args=None):
    rclpy.init(args=args)
    node = PreProcessNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
