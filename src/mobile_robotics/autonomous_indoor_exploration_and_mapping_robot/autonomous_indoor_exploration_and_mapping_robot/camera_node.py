import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
import cv2
import time

class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')

        # --- Parameters ---
        self.declare_parameter('device_id', 0)
        self.declare_parameter('fps', 30)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)

        self.device_id = self.get_parameter('device_id').value
        self.fps = self.get_parameter('fps').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value

        # --- QoS Profile ---
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # --- Publisher ---
        self.publisher = self.create_publisher(Image, '/camera/image_raw', qos)
        self.info_pub = self.create_publisher(CameraInfo,'/camera/rgb/camera_info',qos)
        self.gray_pub = self.create_publisher(Image,'/camera/image_gray',qos)
        self.bridge = CvBridge()

        # --- Optimization: Message Preallocation ---
        # Instead of allocating memory for a new ROS message every frame, 
        # we reuse these single instances to reduce memory fragmentation and CPU overhead.
        
        # BGR8 Message Preallocation
        self.img_msg = Image()
        self.img_msg.header.frame_id = "camera_link"
        
        # Mono8 Message Preallocation
        self.gray_msg = Image()
        self.gray_msg.header.frame_id = "camera_link"

        # --- Camera Setup ---
        self.cap = cv2.VideoCapture(self.device_id, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        # Prevent OpenCV from buffering old frames (fixes "seeing the past" latency)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self.get_logger().error("Could not open the camera")
            raise RuntimeError("Camera failed to initialize")

        # Camera Warm-up to clear initial corrupted frames
        for _ in range(5):
            self.cap.read()

        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.get_logger().info(f"Camera initialized: {actual_width}x{actual_height}")
        
        # --- Diagnostics Setup ---
        self.frame_count = 0
        self.last_diag_time = time.time()
        
        # --- Multi-Threading Setup: Callback Groups ---
        # Separates the heavy capture loop from the diagnostic loop
        self.capture_cb_group = MutuallyExclusiveCallbackGroup()
        self.diag_cb_group = MutuallyExclusiveCallbackGroup()

        self.diag_timer = self.create_timer(
            1.0, 
            self.log_diagnostics, 
            callback_group=self.diag_cb_group
        )
        self.timer = self.create_timer(
            1.0 / self.fps, 
            self.capture_frame, 
            callback_group=self.capture_cb_group
        )

        # Camera Info
        self.camera_info_msg = CameraInfo()
        self.camera_info_msg.distortion_model = "plumb_bob"

        self.camera_info_msg.width = self.width
        self.camera_info_msg.height = self.height
        self.camera_info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        self.camera_info_msg.k = [
            525.0, 0.0, 320.0,
            0.0, 525.0, 240.0,
            0.0, 0.0, 1.0
        ]
        self.camera_info_msg.p = [
            525.0, 0.0, 320.0, 0.0,
            0.0, 525.0, 240.0, 0.0,
            0.0, 0.0, 1.0, 0.0
        ] 
        self.camera_info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]      
        self.camera_info_msg.header.frame_id = "camera_link"

        self.get_logger().info("Camera node started (Multi-threaded Executor active)")

    def capture_frame(self):
        # cap.read() blocks until hardware provides the frame
        ret, frame = self.cap.read()
        
        # Capture timestamp IMMEDIATELY after acquisition unblocks
        capture_time_ros = self.get_clock().now()
        
        # Extract the exact same stamp for perfect synchronization across all publishers
        capture_stamp = capture_time_ros.to_msg()
        
        if not ret:
            self.get_logger().warning("Frame capture failed", throttle_duration_sec=1.0)
            return

        if len(frame.shape) != 3 or frame.shape[2] != 3:
            self.get_logger().error(f"Unexpected frame encoding. Shape: {frame.shape}.", throttle_duration_sec=1.0)
            return

        self.frame_count += 1
        
        # --- 1. Process and load BGR8 Message ---
        cv_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        
        self.img_msg.header.stamp = capture_stamp
        self.img_msg.height = cv_msg.height
        self.img_msg.width = cv_msg.width
        self.img_msg.encoding = cv_msg.encoding
        self.img_msg.is_bigendian = cv_msg.is_bigendian
        self.img_msg.step = cv_msg.step
        self.img_msg.data = cv_msg.data
        
        # --- 2. Process and load Mono8 Message ---
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cv_gray_msg = self.bridge.cv2_to_imgmsg(gray_frame, encoding='mono8')
        
        self.gray_msg.header.stamp = capture_stamp
        self.gray_msg.height = cv_gray_msg.height
        self.gray_msg.width = cv_gray_msg.width
        self.gray_msg.encoding = cv_gray_msg.encoding
        self.gray_msg.is_bigendian = cv_gray_msg.is_bigendian
        self.gray_msg.step = cv_gray_msg.step
        self.gray_msg.data = cv_gray_msg.data
        
        # --- 3. Publish both images ---
        self.publisher.publish(self.img_msg)
        self.gray_pub.publish(self.gray_msg)
        
        # Track and log internal pipeline latency (Capture -> Publish)
        publish_time_ros = self.get_clock().now()
        latency_ms = (publish_time_ros - capture_time_ros).nanoseconds / 1e6
        
        # --- 4. Update and publish CameraInfo with synchronized stamp ---
        self.camera_info_msg.header.stamp = capture_stamp
        self.info_pub.publish(self.camera_info_msg)
        
        if latency_ms > 5.0:
            self.get_logger().warning(f"High pipeline latency: {latency_ms:.2f} ms", throttle_duration_sec=2.0)

    def log_diagnostics(self):
        current_time = time.time()
        elapsed = current_time - self.last_diag_time
        
        # Calculate true elapsed time to avoid ROS timer drift errors
        if elapsed > 0:
            actual_fps = self.frame_count / elapsed
            
            if actual_fps < (self.fps * 0.8):
                 self.get_logger().info(f"PERF WARNING | FPS: {actual_fps:.1f} (Requested: {self.fps})")
            else:
                 self.get_logger().info(f"Diagnostics | FPS: {actual_fps:.1f}")
                 
        self.frame_count = 0
        self.last_diag_time = current_time

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

def main(args=None):
    # Syntax fixed
    rclpy.init(args=args)
    
    # Exception Safety Implemented
    try:
        node = CameraNode()
        
        # Upgraded to MultiThreadedExecutor to support concurrent callback groups
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
        
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Node crashed: {e}")
    finally:
        if 'node' in locals():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()