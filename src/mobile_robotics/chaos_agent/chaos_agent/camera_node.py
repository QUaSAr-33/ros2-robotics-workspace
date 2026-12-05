import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
from geometry_msgs.msg import TransformStamped

from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

import time

class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')

        self.declare_parameter('device_id', 0)
        self.declare_parameter('fps', 30)
        self.declare_parameter('height', 480)
        self.declare_parameter('width', 640)
        self.declare_parameter('camera_url', '')

        self.device_id = self.get_parameter('device_id').value
        self.fps = self.get_parameter('fps').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value
        self.camera_url = self.get_parameter('camera_url').value

        if self.fps <= 0:
            raise ValueError("FPS must be greater than zero")

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        self.img_pub_ = self.create_publisher(Image, '/camera/image_raw', qos)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', qos)
        
        self.bridge = CvBridge()
        
        self.img_msg = Image()
        self.img_msg.header.frame_id = "camera_link"

        self.source = self.camera_url if self.camera_url else self.device_id

        self.cap = self._open_camera_stream()
            
        self.configure_camera()
        
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera stream")
        else:
            self.get_logger().info("Camera stream started.")

        for _ in range(5):
            self.cap.read()
            
        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.get_logger().info(f"Camera Initialized: {actual_height}X{actual_width} at {actual_fps}")
        
        self.frame_count = 0
        self.dropped_frames = 0
        self.dropped_last_period = 0
        self.last_diag_time = time.time()

        self.capture_cb = MutuallyExclusiveCallbackGroup()
        self.diag_cb = MutuallyExclusiveCallbackGroup()

        self.diag_timer = self.create_timer(1.0, self.log_diag, callback_group=self.diag_cb)
        self.timer = self.create_timer(1.0 / self.fps, self.capture_frame, callback_group=self.capture_cb)

        self.camera_info_msg = CameraInfo()
        self.camera_info_msg.distortion_model = "plumb_bob"
        self.camera_info_msg.width = int(actual_width)
        self.camera_info_msg.height = int(actual_height)

        self.camera_info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.camera_info_msg.p = [525.0, 0.0, 320.0, 0.0,
                                  0.0, 525.0, 240.0, 0.0,
                                  0.0, 0.0, 1.0, 0.0]
        self.camera_info_msg.k = [525.0, 0.0, 320.0,
                                  0.0, 525.0, 240.0,
                                  0.0, 0.0, 1.0]
        self.camera_info_msg.r = [1.0, 0.0, 0.0,
                                  0.0, 1.0, 0.0,
                                  0.0, 0.0, 1.0]
        self.camera_info_msg.header.frame_id = "camera_link"

        self.tf_broadcaster = StaticTransformBroadcaster(self)
        self.publish_camera_tf()

        self.get_logger().info("Camera Node Started")

    def _open_camera_stream(self):
        if isinstance(self.source, str) and self.source.startswith("http"):
            return cv2.VideoCapture(self.source)
        else:
            return cv2.VideoCapture(self.source, cv2.CAP_V4L2)

    def configure_camera(self):
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def capture_frame(self):
        ret, frame = self.cap.read()
        capture_time_ros = self.get_clock().now()
        capture_stamp = capture_time_ros.to_msg()
        
        if not ret:
            self.get_logger().warning("Frame Capture Failed", throttle_duration_sec=1.0)
            self.dropped_frames += 1
            self.dropped_last_period += 1
            self.reconnect_camera()
            return
            
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            self.get_logger().error(f"Unexpected Frame Encoding. Shape: {frame.shape}", throttle_duration_sec=1.0)
            return
            
        self.frame_count += 1

        cv_msg = self.bridge.cv2_to_imgmsg(frame, "bgr8")
        cv_msg.header.stamp = capture_stamp
        cv_msg.header.frame_id = "camera_link"

        self.img_pub_.publish(cv_msg)

        publish_time_ros = self.get_clock().now()
        latency_ms = (publish_time_ros - capture_time_ros).nanoseconds / 1e6
        self.camera_info_msg.header.stamp = capture_stamp
        self.info_pub.publish(self.camera_info_msg)
        
        if latency_ms > 5:
            self.get_logger().warning(f"High Camera publisher latency: {latency_ms:.2f} ms", throttle_duration_sec=2.0)
        
    def log_diag(self):
        current_time = time.time()
        elapsed_time = current_time - self.last_diag_time

        if elapsed_time > 0:
            self.get_logger().info(f"Dropped/sec: {self.dropped_last_period} | Total Dropped: {self.dropped_frames}")
            actual_fps = self.frame_count / elapsed_time

            if actual_fps < (self.fps * 0.8):
                self.get_logger().info(f"PERF WARNING | FPS: {actual_fps:.1f} (Requested: {self.fps})")
            else:
                self.get_logger().info(f"Diagnostics | FPS: {actual_fps:.1f}")
                
        self.frame_count = 0
        self.dropped_last_period = 0
        self.last_diag_time = current_time

    def publish_camera_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = "camera_link"
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

    def reconnect_camera(self):
        self.cap.release()
        self.get_logger().warning("Camera disconnected. Attempting reconnect...")

        for _ in range(10):
            self.cap = self._open_camera_stream()

            if self.cap.isOpened():
                self.configure_camera()
                self.get_logger().info("Camera reconnected successfully.")
                return True

            time.sleep(1)

        return False

def main(args=None):
    rclpy.init(args=args)
    try:
        node = CameraNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Node Crashed: {e}")
    finally:
        if 'node' in locals():
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

if __name__ == '__main__':
    main()