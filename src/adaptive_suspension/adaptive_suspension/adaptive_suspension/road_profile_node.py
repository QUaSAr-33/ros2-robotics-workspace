"""
adaptive_suspension/road_profile_node.py

Node: road_profile_node
───────────────────────
Subscribes to raw camera frames and:
  1. Extracts the road ROI (trapezoidal region ahead of tyre).
  2. Applies bird's-eye-view warp for accurate geometry.
  3. Detects bumps via edge detection + contour analysis.
  4. Builds a 1D road height profile across the scan line.
  5. Classifies bump severity.
  6. Publishes annotated image, bump events, road profile JSON.

Subscribes:
  /suspension/camera/raw  (sensor_msgs/Image)

Publishes:
  /suspension/camera/annotated  (sensor_msgs/Image)
  /suspension/road/bumps        (std_msgs/String  — JSON)
  /suspension/road/profile      (std_msgs/String  — JSON)
  /suspension/road/roughness    (std_msgs/Float32)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String, Float32
import cv2
import numpy as np
import json
import time
try:
    from cv_bridge import CvBridge
except ImportError:
    raise SystemExit('cv_bridge not available')
from .topics import (
    TOPIC_RAW_IMAGE, TOPIC_ANNOTATED_IMAGE,
    TOPIC_ROAD_PROFILE, TOPIC_BUMP_EVENTS, TOPIC_ROAD_ROUGHNESS,
    make_road_profile, make_bump_event,
    classify_bump_severity, SEVERITY_COLORS_BGR, SEVERITY_LABELS
)
class RoadProfileNode(Node):
    def __init__(self):
        super().__init__('road_profile_node')
        self.declare_parameter('roi_top_fraction', 0.35)
        self.declare_parameter('edge_canny_low', 50)
        self.declare_parameter('edge_canny_high', 150)
        self.declare_parameter('bump_height_threshold_px', 8)
        self.declare_parameter('bump_min_width_px', 10)
        self.declare_parameter('bump_merge_gap_px', 20)
        self.declare_parameter('pixels_per_meter', 200.0)
        self.declare_parameter('profile_smooth_kernel', 11)
        self.declare_parameter('max_bumps', 10)
        self.roi_top_frac  = self.get_parameter('roi_top_fraction').value
        self.canny_low     = self.get_parameter('edge_canny_low').value
        self.canny_high    = self.get_parameter('edge_canny_high').value
        self.bump_h_thresh = self.get_parameter('bump_height_threshold_px').value
        self.bump_min_w    = self.get_parameter('bump_min_width_px').value
        self.bump_merge    = self.get_parameter('bump_merge_gap_px').value
        self.px_per_m      = self.get_parameter('pixels_per_meter').value
        self.smooth_k      = self.get_parameter('profile_smooth_kernel').value
        self.max_bumps     = self.get_parameter('max_bumps').value
        self.bridge = CvBridge()
        self._bump_id_counter = 0
        self._last_profile = []
        self._last_roughness = 0.0
        self.sub_image = self.create_subscription(
            Image, TOPIC_RAW_IMAGE, self.image_callback, 2)
        self.pub_annotated  = self.create_publisher(Image,   TOPIC_ANNOTATED_IMAGE, 2)
        self.pub_bumps      = self.create_publisher(String,  TOPIC_BUMP_EVENTS,     10)
        self.pub_profile    = self.create_publisher(String,  TOPIC_ROAD_PROFILE,    10)
        self.pub_roughness  = self.create_publisher(Float32, TOPIC_ROAD_ROUGHNESS,  10)
        self.get_logger().info('road_profile_node ready.')
    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Image decode error: {e}')
            return
        h, w = frame.shape[:2]
        roi_y_start = int(h * (1.0 - self.roi_top_frac))
        roi = frame[roi_y_start:h, 0:w].copy()
        if hasattr(self, 'M_perspective'):
            try:
                roi = cv2.warpPerspective(roi, self.M_perspective, (w, h - roi_y_start))
            except Exception as e:
                self.get_logger().warn(f'Perspective warp failed: {e}')
        bumps, profile, roughness = self._analyze_road(roi, w)
        annotated = self._draw_annotations(frame, roi_y_start, bumps, profile, w)
        try:
            ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            ann_msg.header = msg.header
            self.pub_annotated.publish(ann_msg)
        except Exception as e:
            self.get_logger().error(f'Annotated publish error: {e}')
        bumps_json = json.dumps({
            'bumps': bumps,
            'count': len(bumps),
            'ts': time.time()
        })
        self.pub_bumps.publish(String(data=bumps_json))
        profile_json = make_road_profile(
            profile_array=profile,
            roi_rect=(0, roi_y_start, w, h - roi_y_start),
            bump_list=bumps,
            roughness=roughness,
        )
        self.pub_profile.publish(String(data=profile_json))
        self.pub_roughness.publish(Float32(data=float(roughness)))
    def _analyze_road(self, roi: np.ndarray, full_width: int):
        """
        Returns:
            bumps     : list of bump dicts
            profile   : list of floats (height profile, one value per column)
            roughness : float [0..1]
        """
        rh, rw = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        v = np.median(blurred)
        lower = int(max(0,0.66 * v))
        upper = int(min(255,1.33 * v))
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        profile_raw = np.zeros(rw, dtype=np.float32)
        for col in range(rw):
            col_edges = np.where(edges[:, col] > 0)[0]
            if len(col_edges) > 0:
                profile_raw[col] = float(rh - np.median(col_edges))
            else:
                profile_raw[col] = 0.0
        k = max(3, int(self.smooth_k) | 1)
        profile_smooth = cv2.GaussianBlur(
            profile_raw.reshape(1, -1).astype(np.float32), (k, 1), 0)
        profile_smooth = cv2.medianBlur(profile_smooth, 5).flatten()
        profile_norm = profile_smooth.copy()
        bumps = self._detect_bumps_from_profile(profile_smooth, rw, rh)
        contour_bumps = self._detect_bumps_contours(edges, rw, rh)
        bumps = self._merge_bump_lists(bumps, contour_bumps, rw)
        bumps = bumps[:self.max_bumps]
        roughness = float(np.std(profile_smooth) / (np.mean(profile_smooth) + 1e-6))
        roughness = min(1.0, roughness)  # scale to ~[0,1]
        return bumps, profile_norm.tolist(), roughness
    def _detect_bumps_from_profile(self, profile, rw, rh):
        """Detect bumps as regions where profile exceeds threshold."""
        bumps = []
        threshold = self.bump_h_thresh
        in_bump = False
        bump_start = 0
        bump_max = 0
        for col in range(rw):
            val = profile[col]
            if val >= threshold:
                if not in_bump:
                    in_bump = True
                    bump_start = col
                    bump_max = val
                else:
                    bump_max = max(bump_max, val)
            else:
                if in_bump:
                    bump_end = col
                    bump_w = bump_end - bump_start
                    if bump_w >= self.bump_min_w:
                        cx = (bump_start + bump_end) / 2.0
                        severity = classify_bump_severity(
                            bump_max, bump_w, self.px_per_m)
                        self._bump_id_counter += 1
                        bumps.append({
                            'id': self._bump_id_counter,
                            'x_start': bump_start,
                            'x_end': bump_end,
                            'height_px': float(bump_max),
                            'width_px': float(bump_w),
                            'severity': severity,
                            'cx_frac': cx / rw,
                            'distance_m': self._col_to_distance(cx, rw),
                            'ts': time.time(),
                        })
                    in_bump = False
                    bump_max = 0
        if in_bump:
            bump_end = rw
            bump_w = bump_end - bump_start
            if bump_w >= self.bump_min_w:
                cx = (bump_start + bump_end) / 2.0
                severity = classify_bump_severity(
                    bump_max, bump_w, self.px_per_m)
                self._bump_id_counter += 1
                bumps.append({
                    'id': self._bump_id_counter,
                    'x_start': bump_start,
                    'x_end': bump_end,
                    'height_px': float(bump_max),
                    'width_px': float(bump_w),
                    'severity': severity,
                    'cx_frac': cx / rw,
                    'distance_m': self._col_to_distance(cx, rw),
                    'ts': time.time(),
                })
        return bumps
    def _detect_bumps_contours(self, edges, rw, rh):
        """Detect bumps via contours in the edge image."""
        bumps = []
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < self.bump_min_w or ch < self.bump_h_thresh:
                continue
            area = cv2.contourArea(cnt)
            if area < 50:
                continue
            cx = x + cw / 2.0
            severity = classify_bump_severity(ch, cw, self.px_per_m)
            self._bump_id_counter += 1
            bumps.append({
                'id': self._bump_id_counter,
                'x_start': x,
                'x_end': x + cw,
                'height_px': float(ch),
                'width_px': float(cw),
                'severity': severity,
                'cx_frac': cx / rw,
                'distance_m': self._col_to_distance(cx, rw),
                'ts': time.time(),
                'source': 'contour',
            })
        return bumps
    def _merge_bump_lists(self, list_a, list_b, rw):
        """Merge two bump lists, removing spatial duplicates."""
        combined = list_a + list_b
        if not combined:
            return []
        combined.sort(key=lambda b: b['cx_frac'])
        merged = []
        for bump in combined:
            if not merged:
                merged.append(bump)
                continue
            prev = merged[-1]
            gap = abs(bump['cx_frac'] - prev['cx_frac']) * rw
            if gap < self.bump_merge:
                # Keep the higher-severity bump
                if bump['severity'] > prev['severity']:
                    merged[-1] = bump
            else:
                merged.append(bump)
        return merged
    def _col_to_distance(self, col_px: float, rw: int) -> float:
        """
        Map a column position (from bird's-eye ROI) to a lateral distance (m).
        Centre column = 0 m offset, edges = ±(rw/2) / px_per_m metres.
        For a single-lane scan this is the lateral offset from vehicle centre.
        """
        offset_px = col_px - rw / 2.0
        return round(offset_px / self.px_per_m, 4)
    def _draw_annotations(self, frame, roi_y_start, bumps, profile, w):
        annotated = frame.copy()
        h = frame.shape[0]
        roi_h = h - roi_y_start
        cv2.rectangle(annotated,
                      (0, roi_y_start), (w - 1, h - 1),
                      (255, 200, 0), 2)
        cv2.putText(annotated, 'SCAN ZONE', (10, roi_y_start - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1)
        if profile and len(profile) == w:
            pts = []
            for col, val in enumerate(profile):
                y_px = roi_y_start + roi_h - int(val)
                y_px = int(np.clip(y_px, roi_y_start, h - 1))
                pts.append((col, y_px))
            pts = np.array(pts, dtype=np.int32)
            for i in range(len(pts) - 1):
                cv2.line(annotated, tuple(pts[i]), tuple(pts[i + 1]),
                         (0, 255, 220), 1)
        for bump in bumps:
            sev = bump['severity']
            color = SEVERITY_COLORS_BGR[sev]
            label = SEVERITY_LABELS[sev]
            x_s = int(bump['x_start'])
            x_e = int(bump['x_end'])
            bh  = int(bump['height_px'])
            y_top = max(roi_y_start, roi_y_start + roi_h - bh - 10)
            y_bot = h - 1
            cv2.rectangle(annotated, (x_s, y_top), (x_e, y_bot), color, 2)
            cx = (x_s + x_e) // 2
            cv2.arrowedLine(annotated,
                            (cx, roi_y_start + 10),
                            (cx, y_top + 5),
                            color, 2, tipLength=0.3)
            dist_m = bump.get('distance_m', 0.0)
            text = f'{label} {bump["height_px"]:.0f}px d={dist_m:.2f}m'
            cv2.putText(annotated, text,
                        (max(0, x_s), max(roi_y_start + 20, y_top - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        bump_text = f'Bumps detected: {len(bumps)}'
        cv2.putText(annotated, bump_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 0) if len(bumps) == 0 else (0, 100, 255), 2)
        return annotated
def main(args=None):
    rclpy.init(args=args)
    node = RoadProfileNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()
