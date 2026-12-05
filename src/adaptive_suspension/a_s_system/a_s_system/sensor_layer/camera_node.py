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

        # --- Hardware Init ---
        self.cap = cv2.VideoCapture(self.get_parameter('device_id').value, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("Hardware initialization failed.")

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
        # Mock intrinsics for now
        self.base_info.k = [620.0, 0.0, 320.0, 0.0, 620.0, 240.0, 0.0, 0.0, 1.0] 

        # ROI Frame
        if self.enable_roi:
            self.base_roi_info = copy.deepcopy(self.base_info)
            xmin = self.get_parameter('roi_x_min').value
            ymin = self.get_parameter('roi_y_min').value
            
            self.base_roi_info.k[2] -= xmin
            self.base_roi_info.k[5] -= ymin
            self.base_roi_info.width = self.get_parameter('roi_x_max').value - xmin
            self.base_roi_info.height = self.get_parameter('roi_y_max').value - ymin

    def _hardware_capture_loop(self):
        while rclpy.ok() and self.is_running:
            if not self.cap.grab():
                continue
            
            # Issue 7: Capture clock mapped immediately at hardware acquisition layer
            hw_time = self.get_clock().now() 
            current_time = time.time()
            
            ret, frame = self.cap.retrieve()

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
        if self.cap.isOpened():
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