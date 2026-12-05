import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import cv2
import numpy as np
import time
try:
    from cv_bridge import CvBridge
    CV_BRIDGE_AVAILABLE = True
except ImportError:
    CV_BRIDGE_AVAILABLE = False
from .topics import TOPIC_RAW_IMAGE, TOPIC_SYSTEM_STATUS
class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('frame_width', 1280)
        self.declare_parameter('frame_height', 720)
        self.declare_parameter('fps', 30)
        self.declare_parameter('camera_height_m', 0.50)
        self.declare_parameter('camera_tilt_deg', 45.0)
        self.declare_parameter('detection_distance_m', 0.50)
        self.declare_parameter('publish_raw', True)
        self.declare_parameter('fx', 0.0)
        self.declare_parameter('fy', 0.0)
        self.declare_parameter('cx', 0.0)
        self.declare_parameter('cy', 0.0)
        self.declare_parameter('k1', 0.0)
        self.declare_parameter('k2', 0.0)
        self.declare_parameter('p1', 0.0)
        self.declare_parameter('p2', 0.0)
        self.cam_idx    = self.get_parameter('camera_index').value
        self.width      = self.get_parameter('frame_width').value
        self.height     = self.get_parameter('frame_height').value
        self.fps        = self.get_parameter('fps').value
        self.cam_h      = self.get_parameter('camera_height_m').value
        self.tilt_deg   = self.get_parameter('camera_tilt_deg').value
        self.det_dist   = self.get_parameter('detection_distance_m').value
        fx = self.get_parameter('fx').value
        fy = self.get_parameter('fy').value
        cx = self.get_parameter('cx').value
        cy = self.get_parameter('cy').value
        k1 = self.get_parameter('k1').value
        k2 = self.get_parameter('k2').value
        p1 = self.get_parameter('p1').value
        p2 = self.get_parameter('p2').value
        self.calibrated = (fx > 0 and fy > 0)
        if self.calibrated:
            self.camera_matrix = np.array([[fx, 0, cx],
                                            [0, fy, cy],
                                            [0,  0,  1]], dtype=np.float64)
            self.dist_coeffs = np.array([k1, k2, p1, p2], dtype=np.float64)
            self.get_logger().info('Camera calibration loaded — undistortion enabled.')
        else:
            self.get_logger().warn(
                'No calibration parameters provided. '
                'Publishing raw frames without undistortion.')
        self.pub_image = self.create_publisher(Image, TOPIC_RAW_IMAGE, 2)
        self.pub_status = self.create_publisher(String, TOPIC_SYSTEM_STATUS, 2)
        if CV_BRIDGE_AVAILABLE:
            self.bridge = CvBridge()
        else:
            self.get_logger().error(
                'cv_bridge not found! Install: sudo apt install ros-jazzy-cv-bridge')
            raise SystemExit(1)
        self.cap = self._open_camera(self.cam_idx)
        if not self.cap.isOpened():
            self.get_logger().error(
                f'Cannot open camera {self.cam_idx}. '
                'Check: ls /dev/video* and ensure camera is connected.')
            raise SystemExit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        frame = self._probe_frame(self.cap)
        if frame is None:
            self.get_logger().warn(
                'Initial frame capture failed. Retrying with V4L2 backend.')
            self.cap.release()
            self.cap = self._open_camera(self.cam_idx)
            if not self.cap.isOpened():
                self.get_logger().error(
                    f'Cannot reopen camera {self.cam_idx}.')
                raise SystemExit(1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            frame = self._probe_frame(self.cap)
            if frame is None:
                self.get_logger().error(
                    f'Camera {self.cam_idx} opened, but no frames are available.')
                raise SystemExit(1)
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if actual_w == 0 or actual_h == 0:
            actual_h, actual_w = frame.shape[:2]
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.get_logger().info(
            f'Camera opened: {actual_w}x{actual_h} @ {actual_fps:.1f} fps')
        self._compute_perspective(actual_w, actual_h)
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._actual_fps = 0.0
        interval = 1.0 / self.fps
        self.timer = self.create_timer(interval, self.capture_and_publish)
        self.get_logger().info(
            f'camera_node ready | height={self.cam_h}m '
            f'tilt={self.tilt_deg}° detection_dist={self.det_dist}m')

    def _open_camera(self, cam_idx):
        if isinstance(cam_idx, str) and cam_idx.isdigit():
            cam_idx = int(cam_idx)
        if isinstance(cam_idx, int):
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
            if cap.isOpened():
                return cap
            self.get_logger().warn(
                f'Camera index {cam_idx} failed with V4L2; retrying device path.')
            return cv2.VideoCapture(f'/dev/video{cam_idx}', cv2.CAP_V4L2)
        return cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)

    def _probe_frame(self, cap, attempts=5):
        frame = None
        for _ in range(attempts):
            ret, frame = cap.read()
            if ret and frame is not None:
                return frame
        return None

    def _compute_perspective(self, w: int, h: int):
        H = self.cam_h          
        theta = np.radians(self.tilt_deg)
        d_near = 0.05          
        d_far  = self.det_dist 
        f_px = h / (2.0 * np.tan(np.radians(30)))
        def world_to_img(dist_m):
            """Convert road distance (m ahead) to image y-pixel row."""
            angle = theta - np.arctan(dist_m / H)
            y_px = h / 2.0 - f_px * np.tan(angle)
            return int(np.clip(y_px, 0, h - 1))
        y_far  = world_to_img(d_far)
        y_near = world_to_img(d_near)
        x_margin_near = int(w * 0.10)
        x_margin_far  = int(w * 0.20)
        src = np.float32([
            [x_margin_far,      y_far],  
            [w - x_margin_far,  y_far],    
            [w - x_margin_near, y_near],   
            [x_margin_near,     y_near],   
        ])
        dst = np.float32([
            [0,   0],
            [w,   0],
            [w,   h],
            [0,   h],
        ])
        self.M_perspective = cv2.getPerspectiveTransform(src, dst)
        self.M_inv         = cv2.getPerspectiveTransform(dst, src)
        self.roi_src_pts   = src
        self.bev_size      = (w, h)
        self.get_logger().info(
            f'Perspective ROI: y_far={y_far} y_near={y_near} '
            f'src_pts={src.tolist()}')
    def capture_and_publish(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.get_logger().warn('Frame capture failed — skipping.')
            return
        if self.calibrated:
            frame = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
        try:
            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'camera_link'
            self.pub_image.publish(msg)
        except Exception as e:
            self.get_logger().error(f'cv_bridge error: {e}')
            return
        self._frame_count += 1
        now = time.time()
        elapsed = now - self._last_fps_time
        if elapsed >= 2.0:
            self._actual_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._last_fps_time = now
            self.get_logger().debug(f'Camera FPS: {self._actual_fps:.1f}')
    def destroy_node(self):
        if self.cap.isOpened():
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
        rclpy.shutdown()
if __name__ == '__main__':
    main()
