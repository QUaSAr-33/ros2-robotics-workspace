import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
from copy import deepcopy

class PreprocessingNode(Node):
    def __init__(self):
        super().__init__('preprocessing_node')

        self.declare_parameter('clahe_clip', 2.0)
        self.declare_parameter('clahe_grid', 8)
        self.declare_parameter('blur_kernel', 3)
        self.declare_parameter('alpha', 0.0)
        self.declare_parameter('latency_threshold_ms', 20.0)
        self.declare_parameter('enable_diagnostics', True)

        self.clip_limit = self.get_parameter('clahe_clip').value
        self.grid_size = self.get_parameter('clahe_grid').value
        self.blur_k = self.get_parameter('blur_kernel').value
        self.alpha = self.get_parameter('alpha').value
        self.latency_threshold = self.get_parameter('latency_threshold_ms').value
        self.diagnostics_enabled = self.get_parameter('enable_diagnostics').value

        if self.blur_k % 2 == 0:
            self.blur_k += 1

        self.bridge = CvBridge()
        self.clahe = cv2.createCLAHE(clipLimit=self.clip_limit, 
                                     tileGridSize=(self.grid_size, self.grid_size))
        
        self.map1 = None
        self.map2 = None
        self.base_rectified_info = None
        self.is_calibrated = False
        self.has_warned = False

        self.stats = {
            'latency_history': [],
            'max_latency': 0.0,
            'total_frames': 0,
            'spikes': 0
        }

        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        self.info_sub = self.create_subscription(CameraInfo, '/camera/camera_info', self.info_callback, qos)
        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, qos)
        
        self.image_pub = self.create_publisher(Image, '/camera/preprocessed', qos)
        self.rect_rgb_pub = self.create_publisher(Image, '/camera/rectified', qos)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/preprocessed/camera_info', qos)
        self.rect_info_pub = self.create_publisher(CameraInfo, '/camera/rectified/camera_info', qos)

        self.get_logger().info("Infrastructure-Grade Preprocessing Node initialized.")

    def info_callback(self, msg):
        if self.is_calibrated:
            return

        k = np.array(msg.k).reshape((3, 3))
        d = np.array(msg.d)
        w, h = msg.width, msg.height

        new_k, _ = cv2.getOptimalNewCameraMatrix(k, d, (w, h), self.alpha, (w, h))
        
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            k, d, None, new_k, (w, h), cv2.CV_32FC1
        )
        
        self.base_rectified_info = deepcopy(msg)
        self.base_rectified_info.k = new_k.flatten().tolist()
        self.base_rectified_info.p = np.hstack((new_k, np.zeros((3, 1)))).flatten().tolist()
        self.base_rectified_info.d = [0.0] * 5

        self.is_calibrated = True
        self.get_logger().info("Calibration complete. Geometry pipeline stabilized.")

    def image_callback(self, msg):
        if not self.is_calibrated:
            if not self.has_warned:
                self.get_logger().warn("Waiting for CameraInfo to lock geometry...")
                self.has_warned = True
            return

        t_start = self.get_clock().now()

        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            rectified = cv2.remap(cv_img, self.map1, self.map2, cv2.INTER_LINEAR)
            gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
            enhanced = self.clahe.apply(gray)
            
            # Adaptive Blur Logic Placeholder: currently uses static kernel
            # Validates against low-variance (textureless) scenarios
            if self.blur_k > 0:
                final_img = cv2.GaussianBlur(enhanced, (self.blur_k, self.blur_k), 0)
            else:
                final_img = enhanced

            rect_msg = self.bridge.cv2_to_imgmsg(rectified, encoding='bgr8')
            rect_msg.header = msg.header
            self.rect_rgb_pub.publish(rect_msg)

            out_img_msg = self.bridge.cv2_to_imgmsg(final_img, encoding='mono8')
            out_img_msg.header = msg.header
            self.image_pub.publish(out_img_msg)

            # Immutable State Safety: copy base info and apply stamp per frame
            instance_info = deepcopy(self.base_rectified_info)
            instance_info.header = msg.header
            self.info_pub.publish(instance_info)
            self.rect_info_pub.publish(instance_info)

            self.update_diagnostics(t_start)

        except Exception as e:
            self.get_logger().error(f"Critical Pipeline Error: {str(e)}")

    def update_diagnostics(self, start_time):
        t_end = self.get_clock().now()
        latency = (t_end - start_time).nanoseconds / 1e6
        
        self.stats['total_frames'] += 1
        self.stats['max_latency'] = max(self.stats['max_latency'], latency)
        self.stats['latency_history'].append(latency)
        
        if len(self.stats['latency_history']) > 100:
            self.stats['latency_history'].pop(0)

        if latency > self.latency_threshold:
            self.stats['spikes'] += 1
            self.get_logger().debug(f"Latency Spike: {latency:.2f}ms")

        if self.diagnostics_enabled and self.stats['total_frames'] % 300 == 0:
            avg_lat = sum(self.stats['latency_history']) / len(self.stats['latency_history'])
            self.get_logger().info(
                f"DIAGNOSTICS: Avg Latency: {avg_lat:.2f}ms | "
                f"Max: {self.stats['max_latency']:.2f}ms | "
                f"Spikes: {self.stats['spikes']}"
            )

def main(args=None):
    rclpy.init(args=args)
    node = PreprocessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()