import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import message_filters

import cv2
import json
import time
import math

class SemanticMappingNode(Node):
    def __init__(self):
        super().__init__('semantic_mapping_node')

        # --- Parameters ---
        self.declare_parameter('memory_lifespan_sec', 120.0) # Remember objects for 2 minutes
        self.declare_parameter('stationary_velocity_thresh', 1.5)
        self.declare_parameter('camera_width', 640)
        self.declare_parameter('enable_debug_viz', True)

        self.memory_lifespan = self.get_parameter('memory_lifespan_sec').value
        self.stat_thresh = self.get_parameter('stationary_velocity_thresh').value
        self.cam_width = self.get_parameter('camera_width').value
        self.enable_viz = self.get_parameter('enable_debug_viz').value

        # --- Semantic Database (Short-to-Medium Term Memory) ---
        self.semantic_memory = {}
        
        # Semantic Priors
        self.static_classes = {'chair', 'table', 'bottle', 'door', 'tv', 'monitor', 'sofa'}
        self.dynamic_classes = {'person', 'cat', 'dog', 'bird', 'car'}

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.bridge = CvBridge()

        # --- Subscriptions & Synchronizer ---
        self.image_sub = message_filters.Subscriber(self, Image, '/camera/image_raw', qos_profile=qos)
        self.track_sub = message_filters.Subscriber(self, Detection2DArray, '/vision/tracks', qos_profile=qos)
        
        self.ts = message_filters.ApproximateTimeSynchronizer([self.image_sub, self.track_sub], 10, 0.1)
        self.ts.registerCallback(self.sync_callback)

        # --- Publishers ---
        # V1 Output: JSON String representing the robot's understanding of the scene
        self.pub_summary = self.create_publisher(String, '/semantic/summary', 10)
        
        if self.enable_viz:
            self.pub_viz = self.create_publisher(Image, '/semantic/debug', qos)

        # Maintenance Timer (Cleans up forgotten objects)
        self.cleanup_timer = self.create_timer(5.0, self.maintenance_loop)

        self.get_logger().info("Semantic Object Memory System Started")

    def sync_callback(self, img_msg, track_msg):
        current_time = time.time()
        
        # 1. Process Incoming Tracks into Memory
        self.update_memory(track_msg, current_time)

        # 2. Publish Scene Summary
        self.publish_summary()

        # 3. Render Debug Visualization
        if self.enable_viz and hasattr(self, 'pub_viz') and self.pub_viz.get_subscription_count() > 0:
            self.publish_debug(img_msg, current_time)

    def update_memory(self, track_msg, current_time):
        active_ids_this_frame = set()

        for det in track_msg.detections:
            if not det.results:
                continue
                
            # Parse the explicit tracking contract: "class_name|track_id"
            raw_id = det.results[0].hypothesis.class_id
            if '|' not in raw_id:
                continue
                
            class_name, track_id = raw_id.split('|')
            active_ids_this_frame.add(track_id)

            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            w = det.bbox.size_x
            h = det.bbox.size_y
            area = w * h
            
            vx = det.results[0].pose.pose.position.x
            vy = det.results[0].pose.pose.position.y
            velocity_mag = math.hypot(vx, vy)

            # --- Cognitive Processing ---
            
            # A. Region Classification
            if cx < self.cam_width * 0.33:
                region = "left"
            elif cx > self.cam_width * 0.66:
                region = "right"
            else:
                region = "center"

            # B. Motion Categorization
            if velocity_mag < self.stat_thresh:
                motion_state = "stationary"
            else:
                motion_state = "moving_right" if vx > 0 else "moving_left"

            # C. Approach/Recede Heuristic (using BBox area changes)
            approach_state = "stable"
            if track_id in self.semantic_memory:
                prev_area = self.semantic_memory[track_id]['bbox_area']
                area_ratio = area / max(1.0, prev_area)
                if area_ratio > 1.05:
                    approach_state = "approaching"
                elif area_ratio < 0.95:
                    approach_state = "receding"
            
            # D. Static/Dynamic Prior Checking
            behavior_anomaly = False
            if class_name in self.static_classes and motion_state != "stationary":
                behavior_anomaly = True # E.g., a chair is moving (being pushed/carried)

            # --- Update Database ---
            if track_id not in self.semantic_memory:
                self.semantic_memory[track_id] = {
                    'class_name': class_name,
                    'first_seen': current_time,
                    'observation_count': 0,
                    'persistence_score': 0.0
                }

            mem = self.semantic_memory[track_id]
            mem['last_seen'] = current_time
            mem['observation_count'] += 1
            
            # Cap persistence score at 100. It acts as "Confidence in Existence"
            mem['persistence_score'] = min(100.0, mem['persistence_score'] + 2.0) 
            
            mem['region'] = region
            mem['motion_state'] = motion_state
            mem['approach_state'] = approach_state
            mem['behavior_anomaly'] = behavior_anomaly
            mem['bbox_area'] = area
            mem['last_geom'] = [cx, cy, w, h]

        # Decay persistence for objects NOT seen in this frame
        for tid, mem in self.semantic_memory.items():
            if tid not in active_ids_this_frame:
                mem['persistence_score'] = max(0.0, mem['persistence_score'] - 0.5)

    def maintenance_loop(self):
        """Garbage collection for objects out of sight longer than lifespan."""
        current_time = time.time()
        stale_ids = []
        
        for tid, mem in self.semantic_memory.items():
            if (current_time - mem['last_seen']) > self.memory_lifespan:
                stale_ids.append(tid)
                
        for tid in stale_ids:
            del self.semantic_memory[tid]
            self.get_logger().info(f"Memory Purged: Object ID {tid} forgotten.")

    def publish_summary(self):
        """Publishes the internal brain-state as JSON for downstream planners."""
        summary = {
            "timestamp": time.time(),
            "active_entities": len(self.semantic_memory),
            "objects": self.semantic_memory
        }
        
        msg = String()
        msg.data = json.dumps(summary)
        self.pub_summary.publish(msg)

    def publish_debug(self, img_msg, current_time):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        except CvBridgeError:
            return

        # Draw Image Division Lines for Context
        h, w = cv_image.shape[:2]
        cv2.line(cv_image, (int(w*0.33), 0), (int(w*0.33), h), (255, 255, 255), 1, cv2.LINE_DASH)
        cv2.line(cv_image, (int(w*0.66), 0), (int(w*0.66), h), (255, 255, 255), 1, cv2.LINE_DASH)

        for tid, mem in self.semantic_memory.items():
            # Don't draw objects that have been out of sight for more than 2 seconds to keep UI clean,
            # even though they remain in the semantic memory database.
            if (current_time - mem['last_seen']) > 2.0:
                continue
            
            cx, cy, bw, bh = mem['last_geom']
            x1, y1 = int(cx - bw/2), int(cy - bh/2)
            x2, y2 = int(cx + bw/2), int(cy + bh/2)

            color = (255, 0, 255) if mem['behavior_anomaly'] else (0, 255, 255)
            cv2.rectangle(cv_image, (x1, y1), (x2, y2), color, 2)
            
            # Render Semantic State
            labels = [
                f"{mem['class_name']}|{tid} (P:{mem['persistence_score']:.0f})",
                f"Region: {mem['region']}",
                f"Motion: {mem['motion_state']}",
                f"Depth: {mem['approach_state']}"
            ]
            
            for i, label in enumerate(labels):
                cv2.putText(cv_image, label, (x1, y1 - 10 - (i*15)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        try:
            out_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
            out_msg.header = img_msg.header
            self.pub_viz.publish(out_msg)
        except CvBridgeError:
            pass

def main(args=None):
    rclpy.init(args=args)
    try:
        node = SemanticMappingNode()
        rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if 'node' in locals(): node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()