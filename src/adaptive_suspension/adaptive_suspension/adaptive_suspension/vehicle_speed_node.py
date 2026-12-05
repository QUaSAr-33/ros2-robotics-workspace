"""
adaptive_suspension/vehicle_speed_node.py

Node: vehicle_speed_node
────────────────────────
Estimates vehicle speed from optical flow between consecutive camera frames.
The Lucas-Kanade sparse optical flow tracks feature points across frames,
and the displacement magnitude (scaled by camera geometry) gives velocity.

Subscribes:
  /suspension/camera/raw  (sensor_msgs/Image)

Publishes:
  /suspension/vehicle/speed_mps  (std_msgs/Float32)
  /suspension/vehicle/state      (std_msgs/String — JSON)

Methods supported (set via param 'method'):
  'optical_flow' — default, uses camera frames
  'manual'       — constant speed from param 'manual_speed_mps'
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String
import cv2
import numpy as np
import json
import time
from collections import deque
try:
    from cv_bridge import CvBridge
except ImportError:
    raise SystemExit('cv_bridge not available')

from .topics import (
    TOPIC_RAW_IMAGE, TOPIC_VEHICLE_SPEED, TOPIC_VEHICLE_STATE,
    make_vehicle_state
)
class VehicleSpeedNode(Node):
    def __init__(self):
        super().__init__('vehicle_speed_node')
        self.declare_parameter('method', 'optical_flow')
        self.declare_parameter('of_feature_quality', 0.3)
        self.declare_parameter('of_min_distance', 7)
        self.declare_parameter('of_max_corners', 150)
        self.declare_parameter('of_window_size', 21)
        self.declare_parameter('of_pyr_levels', 3)
        self.declare_parameter('road_pixels_per_meter', 200.0)
        self.declare_parameter('manual_speed_mps', 5.0)
        self.declare_parameter('speed_filter_alpha', 0.25)
        self.declare_parameter('publish_hz', 20)
        self.method       = self.get_parameter('method').value
        self.feat_quality = self.get_parameter('of_feature_quality').value
        self.min_dist     = self.get_parameter('of_min_distance').value
        self.max_corners  = self.get_parameter('of_max_corners').value
        self.win_size     = self.get_parameter('of_window_size').value
        self.pyr_levels   = self.get_parameter('of_pyr_levels').value
        self.px_per_m     = self.get_parameter('road_pixels_per_meter').value
        self.manual_speed = self.get_parameter('manual_speed_mps').value
        self.alpha        = self.get_parameter('speed_filter_alpha').value
        self.bridge = CvBridge()
        self.prev_gray = None
        self.prev_pts  = None
        self.prev_time = None
        self.speed_filtered = 0.0
        self.prev_speed = 0.0
        self.speed_history = deque(maxlen=30)
        self.lk_params = dict(
            winSize=(self.win_size, self.win_size),
            maxLevel=self.pyr_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.feature_params = dict(
            maxCorners=self.max_corners,
            qualityLevel=self.feat_quality,
            minDistance=self.min_dist,
            blockSize=7,
        )
        self.sub_image = self.create_subscription(
            Image, TOPIC_RAW_IMAGE, self.image_callback, 2)
        self.pub_speed = self.create_publisher(Float32, TOPIC_VEHICLE_SPEED, 10)
        self.pub_state = self.create_publisher(String,  TOPIC_VEHICLE_STATE,  10)
        self.get_logger().info(
            f'vehicle_speed_node ready | method={self.method}')
    def image_callback(self, msg: Image):
        if self.method == 'manual':
            self._publish_speed(self.manual_speed, 0.0)
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Image decode error: {e}')
            return
        now = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_pts  = self._get_features(gray)
            self.prev_time = now
            return
        dt = now - self.prev_time
        if dt <= 0 or dt > 1.0:
            self.prev_gray = gray
            self.prev_pts  = self._get_features(gray)
            self.prev_time = now
            return
        speed_mps = self.prev_speed
        accel_mps2 = 0.0
        if self.prev_pts is not None and len(self.prev_pts) >= 5:
            # Calculate optical flow
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_pts, None, **self.lk_params)
            if next_pts is not None:
                good_prev = self.prev_pts[status == 1]
                good_next = next_pts[status == 1]
                if len(good_prev) >= 5:
                    # Compute per-point displacement magnitude
                    #displacements = np.linalg.norm(
                        #good_next - good_prev, axis=1)
                    # Median displacement in pixels
                    #median_disp_px = float(np.median(displacements))
                    # Convert to m/s: pixels/frame × frames/sec ÷ px_per_m
                    dy = good_next[:, 1] - good_prev[:, 1]
                    dy = np.abs(dy)
                    if len(dy) > 5:
                        median = np.median(dy)
                        dy = dy[dy < 3 * median]
                    if len(dy) > 0:
                        median_disp_px = float(np.median(dy))
                    else:
                        median_disp_px = 0.0
                    speed_mps = (median_disp_px / dt) / self.px_per_m
                    # Clamp to reasonable vehicle speed range (0–50 m/s ≈ 180 km/h)
                    speed_mps = float(np.clip(speed_mps, 0.0, 50.0))
                    # Low-pass filter
                    self.speed_filtered = (
                        self.alpha * speed_mps
                        + (1.0 - self.alpha) * self.speed_filtered
                    )
                    if self.speed_filtered < 0.05:
                        self.speed_filtered = 0.0
                    speed_mps = self.speed_filtered
                    # Acceleration estimate
                    #accel_mps2 = (speed_mps - self.prev_speed) / dt
                    if dt > 1e-3:
                        accel_mps2 = (speed_mps - self.prev_speed) / dt
                    else:
                        accel_mps2 = 0.0
                    accel_mps2 = float(np.clip(accel_mps2, -20.0, 20.0))
        self.speed_history.append(speed_mps)
        self.prev_speed = speed_mps
        self.prev_pts  = self._get_features(gray)
        self.prev_gray = gray
        self.prev_time = now
        self._publish_speed(speed_mps, accel_mps2)
    def _get_features(self, gray: np.ndarray) -> np.ndarray:
        """Detect Shi-Tomasi corners for optical flow tracking."""
        h = gray.shape[0]
        mask = np.zeros_like(gray)
        mask[h // 2:, :] = 255
        pts = cv2.goodFeaturesToTrack(gray, mask=mask, **self.feature_params)
        if pts is None:
            pts = np.zeros((0, 1, 2), dtype=np.float32)
        return pts
    def _publish_speed(self, speed_mps: float, accel_mps2: float):
        self.pub_speed.publish(Float32(data=float(speed_mps)))
        state_json = make_vehicle_state(speed_mps, accel_mps2)
        self.pub_state.publish(String(data=state_json))
def main(args=None):
    rclpy.init(args=args)
    node = VehicleSpeedNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()
