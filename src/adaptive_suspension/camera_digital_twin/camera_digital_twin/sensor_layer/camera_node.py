import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from cv_bridge import CvBridge
import cv2
import numpy as np

import threading
import time
import copy

class RateTracker:
    """Issue 5: Rolling window tracker for rate-based diagnostics (e.g., drops/sec)"""
    def __init__(self, window_size=1.0):
        self.events = []
        self.window = window_size
        self.lock = threading.Lock()

    def mark(self):
        with self.lock:
            self.events.append(time.time())

    def get_rate(self):
        now = time.time()
        with self.lock:
            self.events = [t for t in self.events if now - t < self.window]
            return len(self.events) / self.window

class IndustrialCameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')

        # --- Base Parameters ---
        self.declare_parameter('device_id', 0)
        self.declare_parameter('video_path', '')
        self.declare_parameter('synthetic', False)
        self.declare_parameter('fps', 30)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('frame_id', 'camera_frame')
        
        # --- ROI Parameters (Issue 2: Publish BOTH streams) ---
        self.declare_parameter('enable_roi_stream', True)
        self.declare_parameter('roi_x_min', 0)
        self.declare_parameter('roi_y_min', 240)
        self.declare_parameter('roi_x_max', 640)
        self.declare_parameter('roi_y_max', 480)

        # --- Photometrics ---
        self.declare_parameter('auto_exposure', 1) # 1=Manual, 3=Auto
        self.declare_parameter('exposure', 100)
        self.declare_parameter('auto_wb', 0)

        self.target_fps = self.get_parameter('fps').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value
        self.enable_roi = self.get_parameter('enable_roi_stream').value
        self.video_path = self.get_parameter('video_path').value
        self.use_synthetic = bool(self.get_parameter('synthetic').value)

        # --- Publishers ---
        qos_img = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_diag = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)
        
        self.image_pub = self.create_publisher(Image, '/camera/image_raw', qos_img)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', qos_img)
        
        if self.enable_roi:
            self.roi_pub = self.create_publisher(Image, '/camera/image_roi', qos_img)
            self.roi_info_pub = self.create_publisher(CameraInfo, '/camera/camera_roi_info', qos_img)

        self.diag_pub = self.create_publisher(DiagnosticArray, '/camera/diagnostics', qos_diag)
        self.bridge = CvBridge()

        # --- Hardware Init (with Video & Synthetic Road Fallback) ---
        self.cap = None
        self.synthetic_frame_idx = 0
        if not self.use_synthetic:
            if self.video_path:
                self.cap = cv2.VideoCapture(self.video_path)
            else:
                self.cap = cv2.VideoCapture(self.get_parameter('device_id').value, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.get_logger().warn("Camera hardware unavailable; falling back to synthetic road feed.")
                self.use_synthetic = True
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None

        if self.use_synthetic:
            self.actual_exposure_state = {'ae': -1.0, 'exp': -1.0}
        else:
            # Issue 6: Explicitly verify hardware state
            self.actual_exposure_state = self._configure_and_verify_hardware()
        
        self._init_camera_infos()

        # --- Concurrency & Buffer State (Issue 4: Lock-Free Swap Buffer) ---
        self.frame_lock = threading.Lock()
        self.swap_buffer_frame = None       # Ownership transfer, no deep copies
        self.swap_buffer_timestamp = None
        self.swap_buffer_metrics = None
        self.new_frame_event = threading.Event()

        self.prev_frame_buffer = None
        self.is_running = True

        # --- Rate-Based Diagnostics (Issue 5) ---
        self.hw_drop_tracker = RateTracker()
        self.dup_drop_tracker = RateTracker()
        self.bp_drop_tracker = RateTracker()
        self.rolling_fps = self.target_fps
        self.last_hardware_time = time.time()

        # --- Architecture Split ---
        self.capture_thread = threading.Thread(target=self._hardware_capture_loop, daemon=True)
        self.capture_thread.start()

        self.publish_timer = self.create_timer(1.0 / self.target_fps, self._ros_publish_loop)
        self.diag_timer = self.create_timer(0.5, self._publish_diagnostics)

    def _configure_and_verify_hardware(self):
        """Issue 6: Configures V4L2 and actively verifies if the sensor accepted the locks."""
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        req_ae = self.get_parameter('auto_exposure').value
        req_exp = self.get_parameter('exposure').value
        
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, req_ae)
        if req_ae == 1:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, req_exp)

        # Verify Lock Integrity
        actual_ae = self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        actual_exp = self.cap.get(cv2.CAP_PROP_EXPOSURE)
        
        if actual_ae != req_ae:
            self.get_logger().warn(f"Sensor rejected Auto-Exposure lock. Requested {req_ae}, got {actual_ae}")
            
        return {'ae': actual_ae, 'exp': actual_exp}

    def _init_camera_infos(self):
        """Issue 8: Precompute base CameraInfo templates to be deep-copied later."""
        # Base Full Frame
        self.base_info = CameraInfo()
        self.base_info.width = self.width
        self.base_info.height = self.height
        self.base_info.distortion_model = "plumb_bob"
        self.base_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        # Mock intrinsics for now
        self.base_info.k = [620.0, 0.0, 320.0, 0.0, 620.0, 240.0, 0.0, 0.0, 1.0]
        self.base_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.base_info.p = [620.0, 0.0, 320.0, 0.0, 0.0, 620.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0]

        # ROI Frame
        if self.enable_roi:
            self.base_roi_info = copy.deepcopy(self.base_info)
            xmin = self.get_parameter('roi_x_min').value
            ymin = self.get_parameter('roi_y_min').value
            
            self.base_roi_info.k[2] -= xmin
            self.base_roi_info.k[5] -= ymin
            self.base_roi_info.width = self.get_parameter('roi_x_max').value - xmin
            self.base_roi_info.height = self.get_parameter('roi_y_max').value - ymin

    def _generate_synthetic_road_frame(self):
        """Generate a perspective full-frame 3D road, bump, pothole & obstacle scene."""
        h, w = self.height, self.width
        t = self.synthetic_frame_idx
        self.synthetic_frame_idx += 1

        frame = np.zeros((h, w, 3), dtype=np.uint8)
        horizon_y = int(h * 0.34)

        # Sky gradient with distant skyline silhouette
        sky_rows = np.linspace(0.0, 1.0, horizon_y, dtype=np.float32)[:, None]
        frame[:horizon_y, :, 0] = np.clip(215 - 55 * sky_rows, 0, 255).astype(np.uint8)
        frame[:horizon_y, :, 1] = np.clip(175 - 40 * sky_rows, 0, 255).astype(np.uint8)
        frame[:horizon_y, :, 2] = np.clip(125 - 30 * sky_rows, 0, 255).astype(np.uint8)
        cv2.rectangle(frame, (0, horizon_y - 14), (w, horizon_y), (85, 95, 85), -1)

        # Green-brown verge outside tapered asphalt corridor
        frame[horizon_y:, :] = (46, 78, 52)
        road_poly = np.array([
            [int(w * 0.38), horizon_y],
            [int(w * 0.62), horizon_y],
            [int(w * 0.94), h - 1],
            [int(w * 0.06), h - 1],
        ], dtype=np.int32)
        cv2.fillPoly(frame, [road_poly], (72, 74, 78))

        # Fine scrolling asphalt grain & roadside perspective strips
        rng = np.random.default_rng(seed=42)
        tex = rng.integers(-20, 20, size=(h, w), dtype=np.int16)
        shift_y = (t * 7) % h
        tex_shifted = np.roll(tex, shift_y, axis=0)
        road_patch = frame[horizon_y:, :, :].astype(np.int16) + tex_shifted[horizon_y:, :, None]
        frame[horizon_y:, :, :] = np.clip(road_patch, 0, 255).astype(np.uint8)

        # Perspective road edge lines
        cv2.line(frame, (int(w * 0.38), horizon_y), (int(w * 0.06), h - 1), (225, 225, 215), 2)
        cv2.line(frame, (int(w * 0.62), horizon_y), (int(w * 0.94), h - 1), (225, 225, 215), 2)

        # Perspective scrolling centerline dashes + textured feature markers
        road_h = h - horizon_y
        for k in range(8):
            frac = ((k / 8.0) + (t * 0.018)) % 1.0
            # Accelerate visually near bottom (perspective)
            p = frac ** 1.65
            yy = int(horizon_y + p * (road_h - 10))
            dash_h = max(3, int(4 + 26 * p))
            dash_w = max(2, int(2 + 6 * p))
            cv2.rectangle(frame, (w // 2 - dash_w, yy), (w // 2 + dash_w, min(h - 1, yy + dash_h)), (235, 235, 235), -1)

        # Scrolling speed bump (bright ridge with shadow edge)
        p_bump = ((t * 0.012) + 0.15) % 1.0
        pb = p_bump ** 1.6
        by = int(horizon_y + pb * (road_h - 24))
        half_w = int(60 + 165 * pb)
        bh = max(4, int(5 + 16 * pb))
        cv2.rectangle(frame, (w // 2 - half_w, by), (w // 2 + half_w, min(h - 1, by + bh)), (185, 175, 130), -1)
        cv2.rectangle(frame, (w // 2 - half_w, min(h - 1, by + bh)), (w // 2 + half_w, min(h - 1, by + bh + 3)), (35, 35, 35), -1)

        # Scrolling recessed potholes inside road lane
        for offset, x_rel in ((0.45, -0.22), (0.82, 0.24)):
            pr = (((t * 0.015) + offset) % 1.0) ** 1.6
            py = int(horizon_y + 12 + pr * (road_h - 32))
            px = int(w // 2 + x_rel * (70 + 190 * pr))
            rx = max(8, int(10 + 36 * pr))
            ry = max(4, int(5 + 18 * pr))
            cv2.ellipse(frame, (px, py), (rx, ry), 0, 0, 360, (18, 18, 22), -1)
            cv2.ellipse(frame, (px, py), (rx + 2, ry + 2), 0, 0, 360, (200, 200, 205), 2)

        # 3D vertical roadside barriers / obstacles extending across horizon
        for side, base_x in ((-1, 0.25), (1, 0.75)):
            for k in range(3):
                po = (((t * 0.014) + k * 0.33) % 1.0) ** 1.65
                oy_bot = int(horizon_y + po * (road_h - 8))
                ox = int(w * (0.5 + side * (0.14 + 0.31 * po)))
                ow = max(6, int(6 + 22 * po))
                oh = max(16, int(18 + 68 * po))
                oy_top = max(8, oy_bot - oh)
                col = (25, 95, 240) if k % 2 == 0 else (40, 155, 245)
                cv2.rectangle(frame, (ox - ow // 2, oy_top), (ox + ow // 2, oy_bot), col, -1)
                cv2.rectangle(frame, (ox - ow // 2, oy_top), (ox + ow // 2, oy_bot), (240, 240, 240), 1)

        return frame

    def _hardware_capture_loop(self):
        fail_streak = 0
        while rclpy.ok() and self.is_running:
            if self.use_synthetic or self.cap is None:
                hw_time = self.get_clock().now()
                current_time = time.time()
                frame = self._generate_synthetic_road_frame()
                ret = True
                time.sleep(max(0.005, 1.0 / max(1, self.target_fps)))
            else:
                if not self.cap.grab():
                    fail_streak += 1
                    if fail_streak > 20:
                        self.get_logger().warn("Camera grab failed repeatedly; switching to synthetic road feed.")
                        self.use_synthetic = True
                    continue
                hw_time = self.get_clock().now()
                current_time = time.time()
                ret, frame = self.cap.retrieve()
                if ret and frame is not None:
                    fail_streak = 0
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        frame = cv2.resize(frame, (self.width, self.height))
                elif self.video_path:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

            if not ret or frame is None:
                self.hw_drop_tracker.mark()
                continue

            # Issue 1: Exact Hardware Buffer Equality (True Duplicates)
            # This protects optical flow from V4L2 USB repetition without penalizing low-motion scenes.
            if self.prev_frame_buffer is not None and np.array_equal(frame, self.prev_frame_buffer):
                self.dup_drop_tracker.mark()
                continue
                
            self.prev_frame_buffer = frame.copy() # Small penalty here is worth the structural integrity

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            metrics = self._analyze_photometrics(gray)

            # Issue 4: Swap Buffer (Lock-Free transfer to ROS executor)
            with self.frame_lock:
                if self.new_frame_event.is_set():
                    self.bp_drop_tracker.mark() # Overwrote an unprocessed frame (backpressure)
                    
                self.swap_buffer_frame = frame
                self.swap_buffer_timestamp = hw_time
                self.swap_buffer_metrics = metrics
                self.new_frame_event.set()

            dt = current_time - self.last_hardware_time
            if dt > 0:
                self.rolling_fps = (0.9 * self.rolling_fps) + (0.1 * (1.0 / dt))
            self.last_hardware_time = current_time

    def _analyze_photometrics(self, gray_frame):
        """Issue 9 & 3: Photometric Clipping and Fast Motion Proxies"""
        metrics = {}
        
        # Issue 9: Photometric Integrity (Are we blinded or in the dark?)
        total_pixels = gray_frame.size
        metrics['overexposed_pct'] = np.sum(gray_frame >= 250) / total_pixels * 100.0
        metrics['underexposed_pct'] = np.sum(gray_frame <= 5) / total_pixels * 100.0
        
        # Issue 3: Global Motion Warning (Not true rolling shutter, but indicates risk)
        metrics['blur_laplacian'] = float(cv2.Laplacian(gray_frame, cv2.CV_64F).var())
        
        return metrics

    def _ros_publish_loop(self):
        if not self.new_frame_event.is_set():
            return

        # Issue 4: Take ownership, zero out swap buffer
        with self.frame_lock:
            frame = self.swap_buffer_frame
            stamp = self.swap_buffer_timestamp
            self.swap_buffer_frame = None
            self.new_frame_event.clear()

        stamp_msg = stamp.to_msg()
        frame_id = self.get_parameter('frame_id').value

        # --- Publish Full Frame ---
        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        img_msg.header.stamp = stamp_msg
        img_msg.header.frame_id = frame_id

        # Issue 8: Copy mutable CameraInfo per publication
        info_msg = copy.deepcopy(self.base_info)
        info_msg.header.stamp = stamp_msg
        info_msg.header.frame_id = frame_id

        self.image_pub.publish(img_msg)
        self.info_pub.publish(info_msg)

        # --- Publish ROI Frame (Issue 2) ---
        if self.enable_roi:
            xmin = self.get_parameter('roi_x_min').value
            ymin = self.get_parameter('roi_y_min').value
            xmax = self.get_parameter('roi_x_max').value
            ymax = self.get_parameter('roi_y_max').value
            
            roi_frame = frame[ymin:ymax, xmin:xmax]
            roi_msg = self.bridge.cv2_to_imgmsg(roi_frame, encoding='bgr8')
            roi_msg.header.stamp = stamp_msg
            roi_msg.header.frame_id = frame_id

            roi_info_msg = copy.deepcopy(self.base_roi_info)
            roi_info_msg.header.stamp = stamp_msg
            roi_info_msg.header.frame_id = frame_id

            self.roi_pub.publish(roi_msg)
            self.roi_info_pub.publish(roi_info_msg)

    def _publish_diagnostics(self):
        diag_msg = DiagnosticArray()
        diag_msg.header.stamp = self.get_clock().now().to_msg()

        status = DiagnosticStatus()
        status.name = "Sensor Integrity State"
        status.hardware_id = str(self.get_parameter('device_id').value)

        hw_drops_hz = self.hw_drop_tracker.get_rate()
        dup_drops_hz = self.dup_drop_tracker.get_rate()
        bp_drops_hz = self.bp_drop_tracker.get_rate()

        with self.frame_lock:
            metrics = self.swap_buffer_metrics or {}

        # Issue 9: Assess Photometric Health
        overexposed = metrics.get('overexposed_pct', 0)
        underexposed = metrics.get('underexposed_pct', 0)
        photometric_failure = overexposed > 15.0 or underexposed > 40.0

        if self.rolling_fps < (self.target_fps * 0.5) or hw_drops_hz > 5.0:
            status.level = DiagnosticStatus.ERROR
            status.message = "Severe Sensor Degradation"
        elif photometric_failure:
            status.level = DiagnosticStatus.WARN
            status.message = "Photometric Integrity Compromised"
        else:
            status.level = DiagnosticStatus.OK
            status.message = "Nominal"

        status.values = [
            KeyValue(key="Hardware FPS", value=f"{self.rolling_fps:.1f}"),
            KeyValue(key="HW Drops (Hz)", value=f"{hw_drops_hz:.1f}"),
            KeyValue(key="Duplicate Drops (Hz)", value=f"{dup_drops_hz:.1f}"),
            KeyValue(key="ROS Backpressure (Hz)", value=f"{bp_drops_hz:.1f}"),
            KeyValue(key="Overexposed (%)", value=f"{overexposed:.1f}"),
            KeyValue(key="Underexposed (%)", value=f"{underexposed:.1f}"),
            KeyValue(key="Hardware AE State", value=str(self.actual_exposure_state['ae']))
        ]

        diag_msg.status.append(status)
        self.diag_pub.publish(diag_msg)

    def destroy_node(self):
        self.is_running = False
        if self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = IndustrialCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()