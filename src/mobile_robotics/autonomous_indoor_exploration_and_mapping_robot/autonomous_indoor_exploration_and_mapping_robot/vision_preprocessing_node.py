import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import time

class VisionPreprocessingNode(Node):
    def __init__(self):
        super().__init__('vision_preprocessing_node')

        # --- Parameters ---
        self.declare_parameter('filter_type', 'gaussian')
        self.declare_parameter('blur_kernel_size', 5)
        self.declare_parameter('bilateral_d', 9)
        self.declare_parameter('bilateral_sigma', 75.0)
        
        self.declare_parameter('clahe_clip_limit', 2.0)
        self.declare_parameter('clahe_tile_grid', 8)
        
        self.declare_parameter('enable_edge_detection', False)
        self.declare_parameter('enable_debug_topics', True)
        
        # 5. Prevent Over-Publishing: Throttle debug streams to every Nth frame
        self.declare_parameter('debug_publish_stride', 3) 

        self.filter_type = self.get_parameter('filter_type').value
        self.k_size = self.get_parameter('blur_kernel_size').value
        self.bilateral_d = self.get_parameter('bilateral_d').value
        self.bilateral_sigma = self.get_parameter('bilateral_sigma').value
        
        self.clip_limit = self.get_parameter('clahe_clip_limit').value
        self.grid_size = self.get_parameter('clahe_tile_grid').value
        self.enable_edges = self.get_parameter('enable_edge_detection').value
        self.enable_debug = self.get_parameter('enable_debug_topics').value
        self.debug_stride = self.get_parameter('debug_publish_stride').value

        self.clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, 
            tileGridSize=(self.grid_size, self.grid_size)
        )

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.bridge = CvBridge()

        # --- Publishers & Subscribers ---
        self.subscription = self.create_subscription(Image, '/camera/image_raw', self.image_callback, qos)
        self.pub_main = self.create_publisher(Image, '/vision/preprocessed', qos)

        # 1. Bug Fix: Initialize safely to None
        self.pub_debug_gray = None
        self.pub_debug_blur = None
        self.pub_debug_clahe = None
        self.pub_debug_edges = None

        if self.enable_debug:
            self.pub_debug_gray = self.create_publisher(Image, '/vision/debug/gray', qos)
            self.pub_debug_blur = self.create_publisher(Image, '/vision/debug/blur', qos)
            self.pub_debug_clahe = self.create_publisher(Image, '/vision/debug/clahe', qos)
            self.pub_debug_edges = self.create_publisher(Image, '/vision/debug/edges', qos)

        # --- Diagnostics & State Setup ---
        self.frames_in = 0
        self.frames_out = 0
        self.last_diag_time = time.perf_counter()
        
        # 6. Stage-wise Profiler dictionary
        self.profiler = {'gray': 0.0, 'blur': 0.0, 'clahe': 0.0, 'edges': 0.0, 'total': 0.0}
        
        # 7. Statelessness Fix: Store prior frame for future temporal reasoning (e.g., optical flow)
        self.prev_gray = None 

        self.diag_timer = self.create_timer(1.0, self.log_diagnostics)
        self.get_logger().info("Vision Preprocessing Node Started")

    def image_callback(self, msg):
        start_time = time.perf_counter()
        self.frames_in += 1

        # 4. Queue / Backpressure Awareness (Freshness check)
        # Converts the hardware timestamp to calculate age in the queue
        msg_time = rclpy.time.Time.from_msg(msg.header.stamp)
        now_time = self.get_clock().now()
        age_ms = (now_time.nanoseconds - msg_time.nanoseconds) / 1e6
        
        if age_ms > 100.0:
            self.get_logger().warning(
                f"Stale frame detected (Age: {age_ms:.1f}ms). Queue is backlogged!", 
                throttle_duration_sec=2.0
            )

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error: {e}", throttle_duration_sec=1.0)
            return

        if cv_image is None or cv_image.size == 0:
            return

        # ==========================================
        # MODULAR PIPELINE EXECUTION & PROFILING
        # ==========================================
        
        # Stage 1: Grayscale
        t0 = time.perf_counter()
        gray = self.apply_grayscale(cv_image)
        self.profiler['gray'] += (time.perf_counter() - t0) * 1000.0
        self.publish_debug(self.pub_debug_gray, gray, msg.header)

        # Stage 2: Noise Reduction
        t1 = time.perf_counter()
        blurred = self.apply_noise_reduction(gray)
        self.profiler['blur'] += (time.perf_counter() - t1) * 1000.0
        self.publish_debug(self.pub_debug_blur, blurred, msg.header)

        # Stage 3: CLAHE
        t2 = time.perf_counter()
        enhanced = self.apply_clahe(blurred)
        self.profiler['clahe'] += (time.perf_counter() - t2) * 1000.0
        self.publish_debug(self.pub_debug_clahe, enhanced, msg.header)

        # Stage 4: Edge Detection
        t3 = time.perf_counter()
        final_image = enhanced
        if self.enable_edges:
            final_image = self.apply_edges(enhanced)
            self.profiler['edges'] += (time.perf_counter() - t3) * 1000.0
            self.publish_debug(self.pub_debug_edges, final_image, msg.header)

        # Update State for next frame
        self.prev_gray = gray.copy() 

        # ==========================================
        # PUBLISH RESULT
        # ==========================================
        try:
            out_msg = self.bridge.cv2_to_imgmsg(final_image, encoding='mono8')
            out_msg.header = msg.header 
            self.pub_main.publish(out_msg)
            self.frames_out += 1
        except CvBridgeError as e:
            self.get_logger().error(f"Publish Error: {e}", throttle_duration_sec=1.0)
            return

        self.profiler['total'] += (time.perf_counter() - start_time) * 1000.0

    # 2. Restored Modular Functions
    def apply_grayscale(self, image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def apply_noise_reduction(self, image):
        if self.filter_type == 'bilateral':
            return cv2.bilateralFilter(image, self.bilateral_d, self.bilateral_sigma, self.bilateral_sigma)
        else:
            k = max(1, self.k_size)
            k = k if k % 2 != 0 else k + 1
            return cv2.GaussianBlur(image, (k, k), 0)

    def apply_clahe(self, image):
        return self.clahe.apply(image)

    def apply_edges(self, image):
        return cv2.Canny(image, 50, 150)

    def publish_debug(self, publisher, image, header):
        # 1 & 5. Safe None check + Sub count check + Frame Stride check
        if publisher is None:
            return
            
        if self.frames_in % self.debug_stride != 0:
            return

        if publisher.get_subscription_count() > 0:
            msg = self.bridge.cv2_to_imgmsg(image, encoding='mono8')
            msg.header = header
            publisher.publish(msg)

    def log_diagnostics(self):
        current_time = time.perf_counter()
        elapsed = current_time - self.last_diag_time
        
        if elapsed > 0 and self.frames_in > 0:
            fps_in = self.frames_in / elapsed
            fps_out = self.frames_out / elapsed
            
            # 6. Calculate average latency per stage
            avg_gray = self.profiler['gray'] / self.frames_in
            avg_blur = self.profiler['blur'] / self.frames_in
            avg_clahe = self.profiler['clahe'] / self.frames_in
            avg_edges = self.profiler['edges'] / self.frames_in
            avg_total = self.profiler['total'] / self.frames_in
            
            self.get_logger().info(
                f"FPS: In {fps_in:.1f} | Out {fps_out:.1f} || "
                f"Latency(ms): Gray {avg_gray:.1f} | Blur {avg_blur:.1f} | "
                f"CLAHE {avg_clahe:.1f} | Edges {avg_edges:.1f} | Total {avg_total:.1f}"
            )
            
        self.frames_in = 0
        self.frames_out = 0
        for k in self.profiler:
            self.profiler[k] = 0.0
        self.last_diag_time = current_time

def main(args=None):
    rclpy.init(args=args)
    try:
        node = VisionPreprocessingNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Preprocessing Node crashed: {e}")
    finally:
        if 'node' in locals():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()