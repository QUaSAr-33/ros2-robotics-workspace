"""
adaptive_suspension/visualization_node.py

Node: visualization_node
─────────────────────────
Renders a live multi-panel OpenCV dashboard:

┌───────────────────────────────────────────────────────────┐
│  ADAPTIVE SUSPENSION DASHBOARD            [STATUS BAR]    │
├──────────────────────────┬────────────────────────────────┤
│                          │  ROAD PROFILE (height plot)    │
│  CAMERA FEED             │  bump markers, severity colors │
│  (annotated)             ├────────────────────────────────┤
│                          │  VEHICLE SPEED                 │
│                          │  rolling graph                  │
├──────────────────────────┼────────────────────────────────┤
│  DAMPING OUTPUT          │  PID TERMS (P/I/D bars)        │
│  rolling graph           │  + current values              │
└──────────────────────────┴────────────────────────────────┘

Subscribes:
  /suspension/camera/annotated     (sensor_msgs/Image)
  /suspension/road/profile         (std_msgs/String — JSON)
  /suspension/road/bumps           (std_msgs/String — JSON)
  /suspension/road/roughness       (std_msgs/Float32)
  /suspension/vehicle/speed_mps   (std_msgs/Float32)
  /suspension/control/damping      (std_msgs/Float32)
  /suspension/control/pid_debug    (std_msgs/String — JSON)
  /suspension/control/predetection (std_msgs/String — JSON)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String, Float32
import cv2
import numpy as np
import json
import time
from collections import deque
import threading

try:
    from cv_bridge import CvBridge
except ImportError:
    raise SystemExit('cv_bridge not available')

from .topics import (
    TOPIC_ANNOTATED_IMAGE, TOPIC_ROAD_PROFILE, TOPIC_BUMP_EVENTS,
    TOPIC_ROAD_ROUGHNESS, TOPIC_VEHICLE_SPEED, TOPIC_DAMPING_CMD,
    TOPIC_PID_DEBUG, TOPIC_PREDETECTION,
    SEVERITY_COLORS_BGR, SEVERITY_LABELS
)

# ── Color palette ─────────────────────────────────────────────────────────────
C_BG       = (18, 18, 24)
C_PANEL    = (28, 28, 38)
C_ACCENT   = (0, 220, 150)
C_WARN     = (0, 130, 255)
C_CRIT     = (30, 50, 230)
C_TEXT     = (220, 220, 230)
C_TEXT_DIM = (100, 100, 120)
C_GREEN    = (50, 210, 80)
C_BLUE     = (255, 160, 30)
C_PURPLE   = (220, 80, 180)
C_YELLOW   = (30, 220, 220)
C_WHITE    = (255, 255, 255)
C_GRID     = (40, 40, 55)

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_MONO  = cv2.FONT_HERSHEY_DUPLEX


def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)


def draw_graph(canvas, history, rect, color,
               label='', unit='', y_min=None, y_max=None,
               fill=True, grid=True):
    """Draw a time-series graph in given rect with optional fill."""
    rx, ry, rw, rh = rect
    data = list(history)
    if not data:
        return

    # Background
    cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_PANEL, -1)

    if y_min is None:
        y_min = min(data) * 0.9
    if y_max is None:
        y_max = max(data) * 1.1 if max(data) > 0 else 1.0
    y_range = max(y_max - y_min, 1e-6)

    def val_to_y(v):
        return int(ry + rh - (v - y_min) / y_range * rh)

    # Grid lines
    if grid:
        for frac in [0.25, 0.5, 0.75]:
            gv = y_min + frac * y_range
            gy = val_to_y(gv)
            cv2.line(canvas, (rx, gy), (rx + rw, gy), C_GRID, 1)

    # Plot line
    n = len(data)
    pts = []
    for i, v in enumerate(data):
        px = rx + int(i * rw / max(n - 1, 1))
        py = val_to_y(v)
        py = int(np.clip(py, ry, ry + rh - 1))
        pts.append((px, py))

    if fill and len(pts) >= 2:
        poly = np.array(
            [(rx, ry + rh)] + pts + [(rx + rw, ry + rh)],
            dtype=np.int32
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

    for i in range(len(pts) - 1):
        cv2.line(canvas, pts[i], pts[i + 1], color, 2)

    # Labels
    if label:
        cv2.putText(canvas, label, (rx + 6, ry + 18),
                    FONT, 0.45, C_TEXT_DIM, 1)
    if data:
        val_text = f'{data[-1]:.1f}{unit}'
        cv2.putText(canvas, val_text, (rx + rw - 80, ry + 18),
                    FONT_MONO, 0.5, color, 1)

    # Y-axis min/max
    cv2.putText(canvas, f'{y_max:.0f}', (rx + 2, ry + 12),
                FONT, 0.32, C_TEXT_DIM, 1)
    cv2.putText(canvas, f'{y_min:.0f}', (rx + 2, ry + rh - 4),
                FONT, 0.32, C_TEXT_DIM, 1)

    # Border
    cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_GRID, 1)


class VisualizationNode(Node):
    def __init__(self):
        super().__init__('visualization_node')

        # ── Parameters ───────────────────────────────────────────────────────
        self.declare_parameter('display_width', 1600)
        self.declare_parameter('display_height', 900)
        self.declare_parameter('camera_panel_w', 800)
        self.declare_parameter('camera_panel_h', 450)
        self.declare_parameter('graph_history', 200)
        self.declare_parameter('show_optical_flow', False)
        self.declare_parameter('window_name', 'Adaptive Suspension Dashboard')

        self.dw       = self.get_parameter('display_width').value
        self.dh       = self.get_parameter('display_height').value
        self.cam_pw   = self.get_parameter('camera_panel_w').value
        self.cam_ph   = self.get_parameter('camera_panel_h').value
        self.hist_len = self.get_parameter('graph_history').value
        self.win_name = self.get_parameter('window_name').value

        # ── Data state (updated by callbacks, read by render) ─────────────────
        self._lock = threading.Lock()
        self.camera_frame     = None
        self.road_profile     = []
        self.bumps            = []
        self.roughness        = 0.0
        self.speed_mps        = 0.0
        self.damping          = 1500.0
        self.pid_p = self.pid_i = self.pid_d = 0.0
        self.pid_error        = 0.0
        self.predetection_active = False
        self.predetection_ts  = 0.0
        self.predetection_bumps = []

        # Rolling histories
        self.speed_hist    = deque(maxlen=self.hist_len)
        self.damping_hist  = deque(maxlen=self.hist_len)
        self.roughness_hist = deque(maxlen=self.hist_len)
        self.pid_p_hist    = deque(maxlen=self.hist_len)
        self.pid_i_hist    = deque(maxlen=self.hist_len)
        self.pid_d_hist    = deque(maxlen=self.hist_len)

        # ── Bridge ────────────────────────────────────────────────────────────
        self.bridge = CvBridge()

        # ── Subscriptions ────────────────────────────────────────────────────
        self.create_subscription(
            Image,  TOPIC_ANNOTATED_IMAGE, self._cb_image,      2)
        self.create_subscription(
            String, TOPIC_ROAD_PROFILE,    self._cb_profile,     10)
        self.create_subscription(
            String, TOPIC_BUMP_EVENTS,     self._cb_bumps,        10)
        self.create_subscription(
            Float32, TOPIC_ROAD_ROUGHNESS, self._cb_roughness,   10)
        self.create_subscription(
            Float32, TOPIC_VEHICLE_SPEED,  self._cb_speed,        10)
        self.create_subscription(
            Float32, TOPIC_DAMPING_CMD,    self._cb_damping,      10)
        self.create_subscription(
            String,  TOPIC_PID_DEBUG,      self._cb_pid_debug,   10)
        self.create_subscription(
            String,  TOPIC_PREDETECTION,   self._cb_predetect,   10)

        # ── Render timer (30 fps) ─────────────────────────────────────────────
        self.render_timer = self.create_timer(1.0 / 30.0, self._render)

        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, self.dw, self.dh)

        self.get_logger().info('visualization_node ready — dashboard opened.')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _cb_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self._lock:
                self.camera_frame = frame
        except Exception:
            pass

    def _cb_profile(self, msg: String):
        try:
            data = json.loads(msg.data)
            with self._lock:
                self.road_profile = data.get('profile', [])
        except Exception:
            pass

    def _cb_bumps(self, msg: String):
        try:
            data = json.loads(msg.data)
            with self._lock:
                self.bumps = data.get('bumps', [])
        except Exception:
            pass

    def _cb_roughness(self, msg: Float32):
        with self._lock:
            self.roughness = float(msg.data)
            self.roughness_hist.append(self.roughness)

    def _cb_speed(self, msg: Float32):
        with self._lock:
            self.speed_mps = float(msg.data)
            self.speed_hist.append(self.speed_mps)

    def _cb_damping(self, msg: Float32):
        with self._lock:
            self.damping = float(msg.data)
            self.damping_hist.append(self.damping)

    def _cb_pid_debug(self, msg: String):
        try:
            data = json.loads(msg.data)
            with self._lock:
                self.pid_p = data.get('p', 0.0)
                self.pid_i = data.get('i', 0.0)
                self.pid_d = data.get('d', 0.0)
                self.pid_error = data.get('error', 0.0)
                self.pid_p_hist.append(abs(self.pid_p))
                self.pid_i_hist.append(abs(self.pid_i))
                self.pid_d_hist.append(abs(self.pid_d))
        except Exception:
            pass

    def _cb_predetect(self, msg: String):
        try:
            data = json.loads(msg.data)
            with self._lock:
                self.predetection_active = True
                self.predetection_ts = time.time()
                self.predetection_bumps = data.get('bumps', [])
        except Exception:
            pass

    # ── Render ────────────────────────────────────────────────────────────────

    def _render(self):
        with self._lock:
            frame        = self.camera_frame.copy() if self.camera_frame is not None else None
            road_profile = list(self.road_profile)
            bumps        = list(self.bumps)
            roughness    = self.roughness
            speed        = self.speed_mps
            damping      = self.damping
            pid_p        = self.pid_p
            pid_i        = self.pid_i
            pid_d        = self.pid_d
            pid_error    = self.pid_error
            speed_hist   = deque(self.speed_hist)
            damp_hist    = deque(self.damping_hist)
            rough_hist   = deque(self.roughness_hist)
            pid_p_hist   = deque(self.pid_p_hist)
            pid_i_hist   = deque(self.pid_i_hist)
            pid_d_hist   = deque(self.pid_d_hist)
            predet_active = self.predetection_active
            predet_ts     = self.predetection_ts
            predet_bumps  = list(self.predetection_bumps)

            # Auto-clear predetection flash after 0.4 s
            if predet_active and (time.time() - predet_ts) > 0.4:
                self.predetection_active = False

        # Build dashboard canvas
        canvas = np.zeros((self.dh, self.dw, 3), dtype=np.uint8)
        canvas[:] = C_BG

        # ── Layout constants ──────────────────────────────────────────────────
        MARGIN = 10
        HEADER = 50
        right_x = self.cam_pw + MARGIN * 2
        right_w = self.dw - right_x - MARGIN
        lower_y = HEADER + self.cam_ph + MARGIN

        # ── Header bar ────────────────────────────────────────────────────────
        cv2.rectangle(canvas, (0, 0), (self.dw, HEADER), C_PANEL, -1)
        cv2.putText(canvas, 'ADAPTIVE SUSPENSION CONTROL SYSTEM',
                    (MARGIN, 33), FONT_MONO, 0.75, C_ACCENT, 1)

        ts_str = time.strftime('%H:%M:%S')
        cv2.putText(canvas, ts_str,
                    (self.dw - 110, 33), FONT, 0.55, C_TEXT_DIM, 1)

        # Speed badge
        spd_kmh = speed * 3.6
        spd_color = C_GREEN if spd_kmh < 50 else (C_WARN if spd_kmh < 100 else C_CRIT)
        cv2.putText(canvas, f'{spd_kmh:.1f} km/h',
                    (self.dw - 280, 33), FONT_MONO, 0.65, spd_color, 1)

        # Damping badge
        cv2.putText(canvas, f'D={damping:.0f} Ns/m',
                    (self.dw - 470, 33), FONT_MONO, 0.65, C_YELLOW, 1)

        # Roughness badge
        rough_color = C_GREEN if roughness < 0.2 else (C_WARN if roughness < 0.5 else C_CRIT)
        cv2.putText(canvas, f'R={roughness:.3f}',
                    (self.dw - 620, 33), FONT_MONO, 0.6, rough_color, 1)

        # Bump count badge
        bump_color = C_GREEN if len(bumps) == 0 else C_CRIT
        cv2.putText(canvas, f'BUMPS: {len(bumps)}',
                    (self.dw - 740, 33), FONT_MONO, 0.6, bump_color, 1)

        # ── Predetection flash overlay ────────────────────────────────────────
        if predet_active:
            alpha = max(0, 1.0 - (time.time() - predet_ts) / 0.4)
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (self.dw, self.dh),
                          (0, 30, 180), -1)
            cv2.addWeighted(overlay, alpha * 0.18, canvas, 1 - alpha * 0.18,
                            0, canvas)
            max_sev = max((b.get('severity', 0) for b in predet_bumps), default=0)
            sev_label = SEVERITY_LABELS.get(max_sev, '')
            cv2.putText(canvas,
                        f'⚡ PREDETECTION: {sev_label} BUMP INCOMING',
                        (MARGIN, HEADER + 30),
                        FONT_MONO, 0.8,
                        SEVERITY_COLORS_BGR.get(max_sev, C_WARN), 2)

        # ── Camera feed panel ─────────────────────────────────────────────────
        cam_rect_x = MARGIN
        cam_rect_y = HEADER + MARGIN
        if frame is not None:
            cam_resized = cv2.resize(frame, (self.cam_pw, self.cam_ph))
            canvas[cam_rect_y:cam_rect_y + self.cam_ph,
                   cam_rect_x:cam_rect_x + self.cam_pw] = cam_resized
        else:
            cv2.rectangle(canvas,
                          (cam_rect_x, cam_rect_y),
                          (cam_rect_x + self.cam_pw, cam_rect_y + self.cam_ph),
                          C_PANEL, -1)
            cv2.putText(canvas, 'Waiting for camera...',
                        (cam_rect_x + self.cam_pw // 2 - 100,
                         cam_rect_y + self.cam_ph // 2),
                        FONT, 0.7, C_TEXT_DIM, 1)

        cv2.rectangle(canvas,
                      (cam_rect_x, cam_rect_y),
                      (cam_rect_x + self.cam_pw, cam_rect_y + self.cam_ph),
                      C_ACCENT if not predet_active else C_CRIT, 2)
        cv2.putText(canvas, 'CAMERA FEED',
                    (cam_rect_x + 6, cam_rect_y - 4),
                    FONT, 0.42, C_TEXT_DIM, 1)

        # ── Road profile panel (right top) ────────────────────────────────────
        profile_rect = (right_x, HEADER + MARGIN,
                        right_w, self.cam_ph // 2 - MARGIN)
        self._draw_road_profile_panel(canvas, profile_rect, road_profile,
                                      bumps, roughness)

        # ── Speed graph (right middle) ────────────────────────────────────────
        spd_ry = HEADER + MARGIN + self.cam_ph // 2
        spd_rh = self.cam_ph // 2 - MARGIN
        draw_graph(canvas, speed_hist,
                   (right_x, spd_ry, right_w, spd_rh),
                   C_GREEN, 'SPEED', ' m/s', y_min=0, y_max=30)
        cv2.putText(canvas, 'VEHICLE SPEED',
                    (right_x + 6, spd_ry - 4), FONT, 0.42, C_TEXT_DIM, 1)

        # ── Damping graph (lower left) ────────────────────────────────────────
        damp_w = (self.dw - MARGIN * 3) // 2
        damp_rh = self.dh - lower_y - MARGIN
        draw_graph(canvas, damp_hist,
                   (MARGIN, lower_y, damp_w, damp_rh),
                   C_YELLOW, 'DAMPING OUTPUT', ' Ns/m',
                   y_min=400, y_max=5200)
        cv2.putText(canvas, 'DAMPING COEFFICIENT (Ns/m)',
                    (MARGIN + 6, lower_y - 4), FONT, 0.42, C_TEXT_DIM, 1)

        # ── PID terms panel (lower right) ────────────────────────────────────
        pid_x = MARGIN * 2 + damp_w
        pid_w = self.dw - pid_x - MARGIN
        self._draw_pid_panel(canvas, (pid_x, lower_y, pid_w, damp_rh),
                              pid_p, pid_i, pid_d, pid_error,
                              pid_p_hist, pid_i_hist, pid_d_hist)

        cv2.imshow(self.win_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.get_logger().info('Visualization window closed by user.')
            rclpy.shutdown()

    # ── Road profile panel ────────────────────────────────────────────────────

    def _draw_road_profile_panel(self, canvas, rect, profile, bumps, roughness):
        rx, ry, rw, rh = rect
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_PANEL, -1)

        cv2.putText(canvas, 'ROAD PROFILE SCAN',
                    (rx + 6, ry - 4), FONT, 0.42, C_TEXT_DIM, 1)

        if not profile:
            cv2.putText(canvas, 'No profile data',
                        (rx + rw // 2 - 50, ry + rh // 2),
                        FONT, 0.5, C_TEXT_DIM, 1)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_GRID, 1)
            return

        n = len(profile)
        if n == 0:
            return

        # Normalize profile for display
        p_arr = np.array(profile, dtype=np.float32)
        p_min, p_max = float(p_arr.min()), float(p_arr.max())
        p_range = max(p_max - p_min, 1.0)

        # Baseline (road surface) at 80% height
        baseline_y = ry + int(rh * 0.8)
        cv2.line(canvas, (rx, baseline_y), (rx + rw, baseline_y),
                 C_GRID, 1)

        # Profile polygon fill
        pts_top = []
        for i, val in enumerate(profile):
            px = rx + int(i * rw / max(n - 1, 1))
            py = baseline_y - int((val - p_min) / p_range * (rh * 0.6))
            py = int(np.clip(py, ry + 5, ry + rh - 5))
            pts_top.append((px, py))

        if len(pts_top) >= 2:
            poly = np.array(
                pts_top + [(rx + rw, baseline_y), (rx, baseline_y)],
                dtype=np.int32
            )
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], C_ACCENT)
            cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, canvas)
            for i in range(len(pts_top) - 1):
                cv2.line(canvas, pts_top[i], pts_top[i + 1], C_ACCENT, 1)

        # Mark bumps on profile
        for bump in bumps:
            sev = bump.get('severity', 0)
            color = SEVERITY_COLORS_BGR.get(sev, C_WARN)
            cx_frac = bump.get('cx_frac', 0.5)
            bx = rx + int(cx_frac * rw)
            bh_px = bump.get('height_px', 0)
            by = baseline_y - int(bh_px / p_range * rh * 0.6)
            by = int(np.clip(by, ry + 5, baseline_y))

            # Spike marker
            cv2.line(canvas, (bx, baseline_y), (bx, by), color, 2)
            cv2.circle(canvas, (bx, by), 5, color, -1)

            label = SEVERITY_LABELS.get(sev, '')
            cv2.putText(canvas, label[:3],
                        (bx - 10, by - 8), FONT, 0.35, color, 1)

        # Roughness bar
        rough_bar_w = int(rw * roughness)
        rough_color = (C_GREEN if roughness < 0.2
                       else C_WARN if roughness < 0.5 else C_CRIT)
        cv2.rectangle(canvas,
                      (rx, ry + rh - 10),
                      (rx + rough_bar_w, ry + rh - 4),
                      rough_color, -1)
        cv2.putText(canvas, f'roughness={roughness:.3f}',
                    (rx + rw - 130, ry + rh - 4),
                    FONT, 0.35, C_TEXT_DIM, 1)

        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_GRID, 1)

    # ── PID panel ─────────────────────────────────────────────────────────────

    def _draw_pid_panel(self, canvas, rect,
                         p, i, d, error,
                         p_hist, i_hist, d_hist):
        rx, ry, rw, rh = rect
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_PANEL, -1)
        cv2.putText(canvas, 'PID CONTROLLER TERMS',
                    (rx + 6, ry - 4), FONT, 0.42, C_TEXT_DIM, 1)

        third_w = (rw - 10) // 3
        sub_h   = rh - 50

        # P term graph
        draw_graph(canvas, p_hist,
                   (rx, ry, third_w, sub_h),
                   C_GREEN, 'P', '', y_min=0, fill=True, grid=False)
        # I term graph
        draw_graph(canvas, i_hist,
                   (rx + third_w + 5, ry, third_w, sub_h),
                   C_BLUE, 'I', '', y_min=0, fill=True, grid=False)
        # D term graph
        draw_graph(canvas, d_hist,
                   (rx + 2 * (third_w + 5), ry, third_w, sub_h),
                   C_PURPLE, 'D', '', y_min=0, fill=True, grid=False)

        # Current values text
        cv2.putText(canvas,
                    f'P={p:+.2f}  I={i:+.2f}  D={d:+.2f}  err={error:+.4f}',
                    (rx + 6, ry + rh - 8),
                    FONT_MONO, 0.42, C_TEXT, 1)

        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), C_GRID, 1)


def main(args=None):
    rclpy.init(args=args)
    node = VisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
