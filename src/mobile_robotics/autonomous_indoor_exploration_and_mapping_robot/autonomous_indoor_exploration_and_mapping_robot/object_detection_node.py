import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import time

# Requires: pip install ultralytics
from ultralytics import YOLO

class ObjectDetectionNode(Node):
    def __init__(self):
        super().__init__('object_detection_node')

        # --- Parameters ---
        default_yolo = '/home/admirer/workspace/models/yolo/yolov8n.pt'
        self.declare_parameter('model_path', default_yolo)
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('enable_debug_viz', True)
        
        # 3. Explicit Frame Skipping Strategy
        # If camera is 30 FPS and Jetson runs YOLO at 10 FPS, stride should be 3
        self.declare_parameter('process_stride', 3) 

        self.model_path = self.get_parameter('model_path').value
        self.conf_thresh = self.get_parameter('confidence_threshold').value
        self.enable_viz = self.get_parameter('enable_debug_viz').value
        self.process_stride = self.get_parameter('process_stride').value

        # --- ML Model Initialization ---
        self.get_logger().info(f"Loading YOLO model from: {self.model_path}...")
        try:
            self.model = YOLO(self.model_path)
            self.get_logger().info("YOLO model loaded successfully.")
            
            # Extract class names dictionary for Semantic Mapping
            self.class_names = self.model.names 
        except Exception as e:
            self.get_logger().error(f"Failed to load ML model: {e}")
            raise RuntimeError("Detection framework failed to initialize")

        self.bridge = CvBridge()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # --- Subscriptions & Publishers ---
        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, qos
        )
        self.pub_detections = self.create_publisher(
            Detection2DArray, '/vision/detections', qos
        )

        if self.enable_viz:
            self.pub_viz = self.create_publisher(Image, '/vision/debug/detections', qos)

        # --- Diagnostics ---
        self.frames_in = 0
        self.frames_processed = 0
        self.total_detections = 0
        self.last_diag_time = time.perf_counter()
        self.inference_times = []
        
        self.diag_timer = self.create_timer(1.0, self.log_diagnostics)

    def image_callback(self, msg):
        self.frames_in += 1

        # 3. Explicit Frame Skipping (Throttle input to match inference capacity)
        if self.frames_in % self.process_stride != 0:
            return

        # Queue freshness check
        msg_time = rclpy.time.Time.from_msg(msg.header.stamp)
        now_time = self.get_clock().now()
        age_ms = (now_time.nanoseconds - msg_time.nanoseconds) / 1e6
        
        if age_ms > 150.0:
            self.get_logger().warning(
                f"Skipping stale frame (Age: {age_ms:.1f}ms). Inference queue backing up!", 
                throttle_duration_sec=2.0
            )
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error: {e}", throttle_duration_sec=1.0)
            return

        # ==========================================
        # INFERENCE EXECUTION
        # ==========================================
        t_infer_start = time.perf_counter()
        
        results = self.model(cv_image, conf=self.conf_thresh, verbose=False)
        
        infer_latency = (time.perf_counter() - t_infer_start) * 1000.0
        self.inference_times.append(infer_latency)
        self.frames_processed += 1

        # ==========================================
        # PARSE RESULTS & PUBLISH
        # ==========================================
        detection_array_msg = Detection2DArray()
        detection_array_msg.header = msg.header
        
        frame_detection_count = 0

        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            
            # 5. OPTIMIZATION: Bulk transfer tensors from GPU to CPU at once
            # Doing this inside the loop causes massive synchronization bottlenecks
            xywh_array = boxes.xywh.cpu().numpy()
            cls_array = boxes.cls.cpu().numpy()
            conf_array = boxes.conf.cpu().numpy()
            
            for i in range(len(boxes)):
                conf = float(conf_array[i])
                
                # 6. Secondary Manual Confidence Filter
                if conf < self.conf_thresh:
                    continue

                det_msg = Detection2D()
                det_msg.header = msg.header
                
                # Assign Spatial Bounds
                det_msg.bbox.center.position.x = float(xywh_array[i][0])
                det_msg.bbox.center.position.y = float(xywh_array[i][1])
                det_msg.bbox.size_x = float(xywh_array[i][2])
                det_msg.bbox.size_y = float(xywh_array[i][3])
                
                # 1. Semantic String Mapping (e.g., "person" instead of "0")
                class_id_int = int(cls_array[i])
                semantic_class_name = self.class_names.get(class_id_int, f"unknown_{class_id_int}")
                
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id = semantic_class_name
                hypothesis.hypothesis.score = conf
                det_msg.results.append(hypothesis)
                
                detection_array_msg.detections.append(det_msg)
                frame_detection_count += 1

        self.total_detections += frame_detection_count
        self.pub_detections.publish(detection_array_msg)

        # ==========================================
        # LAZY DEBUG VISUALIZATION
        # ==========================================
        # 8. Visualization Bottleneck bypassed: plotting only happens if actively viewed
        if self.enable_viz and hasattr(self, 'pub_viz') and self.pub_viz.get_subscription_count() > 0:
            viz_frame = results[0].plot() 
            try:
                viz_msg = self.bridge.cv2_to_imgmsg(viz_frame, encoding='bgr8')
                viz_msg.header = msg.header
                self.pub_viz.publish(viz_msg)
            except CvBridgeError as e:
                self.get_logger().error(f"Viz Publish Error: {e}", throttle_duration_sec=1.0)

    def log_diagnostics(self):
        current_time = time.perf_counter()
        elapsed = current_time - self.last_diag_time
        
        if elapsed > 0 and self.frames_processed > 0:
            actual_fps = self.frames_processed / elapsed
            avg_infer = sum(self.inference_times) / len(self.inference_times)
            
            # 4. Diagnostics: Track detections per frame to catch hallucination/false positive spikes
            avg_detections = self.total_detections / self.frames_processed
            
            self.get_logger().info(
                f"ML Diagnostics | Processed FPS: {actual_fps:.1f} | "
                f"Avg Infer: {avg_infer:.1f}ms | Avg Detections/Frame: {avg_detections:.1f}"
            )
            
        # Reset diagnostics
        self.frames_processed = 0
        self.total_detections = 0
        self.inference_times.clear()
        self.last_diag_time = current_time

def main(args=None):
    rclpy.init(args=args)
    try:
        node = ObjectDetectionNode()
        # Single threaded is fine here because the process_stride inherently 
        # manages the queue backlog, but a MultiThreadedExecutor + MutuallyExclusiveCallbackGroup
        # could be used if you want the inference to truly detach from the ROS subscriber queue.
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Detection Node crashed: {e}")
    finally:
        if 'node' in locals():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()