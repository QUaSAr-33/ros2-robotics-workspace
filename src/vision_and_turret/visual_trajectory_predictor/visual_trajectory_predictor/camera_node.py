import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraNode(Node):
    """Publishes video, webcam, or synthetic parabolic/orbiting target frames."""

    def __init__(self):
        super().__init__('camera_node')
        self.declare_parameter('device_id', 0)
        self.declare_parameter('video_path', '')
        self.declare_parameter('synthetic', False)
        self.declare_parameter('visualize', False)
        self.declare_parameter('fps', 30)

        dev = int(self.get_parameter('device_id').value)
        self.video_path = str(self.get_parameter('video_path').value)
        self.use_synthetic = bool(self.get_parameter('synthetic').value)
        self.visualize = bool(self.get_parameter('visualize').value)
        fps = max(1, int(self.get_parameter('fps').value))

        self.bridge = CvBridge()
        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)
        self.cap = None
        self._synth_idx = 0

        if not self.use_synthetic:
            src = self.video_path if self.video_path else dev
            backend = cv2.CAP_ANY if self.video_path else cv2.CAP_V4L2
            self.cap = cv2.VideoCapture(src, backend)
            if not self.cap.isOpened():
                self.get_logger().warn('Camera unavailable; switching to synthetic moving target stream.')
                self.use_synthetic = True
                self.cap.release()
                self.cap = None
            else:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.timer = self.create_timer(1.0 / fps, self.timer_callback)
        self.get_logger().info(f'Motion Prediction camera_node started (synthetic={self.use_synthetic}).')

    def _generate_synthetic_frame(self):
        t = self._synth_idx
        self._synth_idx += 1
        frame = np.full((480, 640, 3), 25, dtype=np.uint8)
        cx = int(320 + 210 * np.cos(t * 0.055))
        cy = int(240 + 140 * np.sin(t * 0.08))
        cv2.circle(frame, (cx, cy), 22, (15, 15, 240), -1)
        return frame

    def timer_callback(self):
        if self.use_synthetic or self.cap is None:
            frame = self._generate_synthetic_frame()
        else:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                if self.video_path:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.use_synthetic = True
                    frame = self._generate_synthetic_frame()
            frame = cv2.resize(frame, (640, 480))

        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_frame'
        self.publisher_.publish(msg)

        if self.visualize:
            try:
                cv2.imshow('Camera Feed', frame)
                cv2.waitKey(1)
            except Exception:
                self.visualize = False

    def destroy_node(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        if self.visualize:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
