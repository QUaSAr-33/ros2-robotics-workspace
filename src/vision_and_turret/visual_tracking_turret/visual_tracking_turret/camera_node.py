import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraNode(Node):
    """Publishes camera frames from URL, video file, webcam, or synthetic hand-target fallback."""

    def __init__(self):
        super().__init__('camera_node')

        self.declare_parameter('camera_url', '')
        self.declare_parameter('video_path', '')
        self.declare_parameter('device_id', 0)
        self.declare_parameter('synthetic', False)
        self.declare_parameter('fps', 20)

        self.url = str(self.get_parameter('camera_url').value)
        self.video_path = str(self.get_parameter('video_path').value)
        self.device_id = int(self.get_parameter('device_id').value)
        self.use_synthetic = bool(self.get_parameter('synthetic').value)
        fps = max(1, int(self.get_parameter('fps').value))

        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)
        self.bridge = CvBridge()
        self._synth_idx = 0
        self._fail_count = 0
        self.cap = None

        # Precompute target BGR color strictly inside HSV [97..119, 91..195, 43..255]
        hsv_pixel = np.uint8([[[108, 150, 210]]])
        self._target_bgr = tuple(int(c) for c in cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0])

        if not self.use_synthetic:
            src = self.video_path if self.video_path else (self.url if self.url else self.device_id)
            if isinstance(src, str) and src.startswith('http'):
                # Probe HTTP endpoint briefly before committing
                cap = cv2.VideoCapture(src)
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        self.cap = cap
                    else:
                        cap.release()
            elif src != '':
                backend = cv2.CAP_ANY if self.video_path else cv2.CAP_V4L2
                cap = cv2.VideoCapture(src, backend)
                if cap.isOpened():
                    self.cap = cap
                else:
                    cap.release()

            if self.cap is None:
                self.get_logger().warn(f'Camera source {src!r} unavailable; using synthetic turret target stream.')
                self.use_synthetic = True

        self.timer = self.create_timer(1.0 / fps, self.timer_callback)
        self.get_logger().info(f'Turret camera_node started (synthetic={self.use_synthetic}).')

    def _generate_synthetic_frame(self):
        t = self._synth_idx
        self._synth_idx += 1
        frame = np.full((240, 320, 3), 32, dtype=np.uint8)
        cx = int(160 + 95 * np.cos(t * 0.08))
        cy = int(120 + 65 * np.sin(t * 0.11))
        cv2.circle(frame, (cx, cy), 26, self._target_bgr, -1)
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
                    self._fail_count += 1
                    if self._fail_count > 10:
                        self.get_logger().warn('Capture stream failed; switching to synthetic fallback.')
                        self.use_synthetic = True
                    return
            self._fail_count = 0
            frame = cv2.resize(frame, (320, 240))

        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_link'
        self.publisher_.publish(msg)

    def destroy_node(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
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


if __name__ == '__main__':
    main()
