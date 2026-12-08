import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class CameraNode(Node):
    """Publishes road frames from video file, webcam, or synthetic pothole road fallback."""

    def __init__(self):
        super().__init__('camera_node')

        self.declare_parameter('device_id', 0)
        self.declare_parameter('fps', 30)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('video_path', '')
        self.declare_parameter('loop_video', True)
        self.declare_parameter('synthetic', False)

        self.device_id = self.get_parameter('device_id').value
        self.fps = max(1, int(self.get_parameter('fps').value))
        self.width = int(self.get_parameter('width').value)
        self.height = int(self.get_parameter('height').value)
        self.video_path = str(self.get_parameter('video_path').value)
        self.loop_video = bool(self.get_parameter('loop_video').value)
        self.use_synthetic = bool(self.get_parameter('synthetic').value)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.publisher = self.create_publisher(Image, '/camera/image_raw', qos)
        self.bridge = CvBridge()
        self._synth_idx = 0
        self._fail_count = 0

        source = self.video_path if self.video_path else self.device_id
        self.cap = None
        if not self.use_synthetic:
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                self.get_logger().warning(f"Could not open capture source {source}; falling back to synthetic road feed.")
                self.use_synthetic = True
                self.cap.release()
                self.cap = None
            else:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not self.video_path:
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._capture_busy = False
        self.timer_cb_group = MutuallyExclusiveCallbackGroup()
        self.timer = self.create_timer(
            1.0 / self.fps,
            self.capture_frame,
            callback_group=self.timer_cb_group
        )

        self.get_logger().info(
            f"Camera Node Started | source={'synthetic' if self.use_synthetic else source} | fps={self.fps}"
        )

    def _generate_synthetic_frame(self):
        w, h = self.width, self.height
        t = self._synth_idx
        self._synth_idx += 1
        frame = np.full((h, w, 3), 85, dtype=np.uint8)
        frame[:h // 3, :] = (160, 145, 130)
        for k in range(0, 10):
            yy = int(h // 3 + ((k * 45 + t * 6) % (2 * h // 3)))
            cv2.rectangle(frame, (w // 2 - 5, yy), (w // 2 + 5, min(h - 1, yy + 20)), (230, 230, 230), -1)
        py = int(h // 2 + ((t * 7) % (h // 2 - 30)))
        cv2.ellipse(frame, (w // 2, py), (48, 24), 0, 0, 360, (25, 25, 30), -1)
        cv2.ellipse(frame, (w // 2, py), (50, 26), 0, 0, 360, (200, 200, 200), 2)
        return frame

    def capture_frame(self):
        if self._capture_busy:
            return
        self._capture_busy = True
        try:
            if self.use_synthetic or self.cap is None:
                frame = self._generate_synthetic_frame()
            else:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    if self.video_path and self.loop_video:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self.cap.read()
                    if not ret or frame is None:
                        self._fail_count += 1
                        if self._fail_count > 10:
                            self.get_logger().warning("Capture source failing; switching to synthetic road feed.")
                            self.use_synthetic = True
                        return
                self._fail_count = 0
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            msg.header.stamp = self.get_clock().now().to_msg()
            self.publisher.publish(msg)
        finally:
            self._capture_busy = False

    def destroy_node(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
