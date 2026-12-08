import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
from ultralytics import YOLO
import json
class PerceptionNode(Node):
    def __init__(self):
        super().__init__('perception_node')
        self.declare_parameter('enable_synthetic_person', False)
        self.enable_synthetic_person = bool(self.get_parameter('enable_synthetic_person').value)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            sensor_qos
        )
        self.image_pub = self.create_publisher(Image, '/detections', 10)
        self.data_pub = self.create_publisher(String, '/data', 10)
        self.bridge = CvBridge()
        weights = '/home/admirer/workspace/models/yolo/yolov8n.pt'
        self.model = YOLO(weights if os.path.exists(weights) else 'yolov8n.pt')
        self.frame_count = 0
        self.get_logger().info(
            f"Perception Node Started (enable_synthetic_person={self.enable_synthetic_person})"
        )

    def image_callback(self, msg):
        self.frame_count += 1
        if self.frame_count % 2 != 0:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w, _ = frame.shape
        detections = []
        person_seen = False

        results = self.model(frame, verbose=False)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if cls == 0 and conf >= 0.35:
                    person_seen = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    detections.append({
                        "type": "person",
                        "x": cx / w,
                        "y": cy / h,
                        "area": ((x2 - x1) * (y2 - y1)) / float(w * h),
                        "conf": conf,
                    })
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 30), 2)
                    cv2.putText(frame, f"PERSON {conf:.2f}", (x1, max(18, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 160, 30), 2)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_red = (
            cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
            + cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
        )
        mask_yellow = cv2.inRange(hsv, np.array([18, 90, 90]), np.array([36, 255, 255]))
        detections += self.process_color(mask_red, frame, "red_ball", (0, 0, 255), w, h)
        detections += self.process_color(mask_yellow, frame, "yellow_ball", (0, 255, 255), w, h)

        if self.enable_synthetic_person and not person_seen:
            mask_person = cv2.inRange(hsv, np.array([92, 110, 80]), np.array([120, 255, 255]))
            detections += self.process_color(
                mask_person, frame, "person", (255, 160, 30), w, h, min_area=900, min_aspect=1.4
            )

        cv2.drawMarker(frame, (w // 2, h // 2), (200, 200, 200), cv2.MARKER_CROSS, 18, 1)
        annotated_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        annotated_msg.header = msg.header
        self.image_pub.publish(annotated_msg)

        data_msg = String()
        data_msg.data = json.dumps(detections)
        self.data_pub.publish(data_msg)

    def process_color(self, mask, frame, label, color, w, h, min_area=400, min_aspect=0.0):
        results = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area <= min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if min_aspect > 0.0 and (bh / max(1.0, float(bw))) < min_aspect:
                continue
            cx = x + bw // 2
            cy = y + bh // 2
            results.append({
                "type": label,
                "x": cx / w,
                "y": cy / h,
                "area": area / float(w * h),
                "conf": 0.95,
            })
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.putText(frame, label.upper(), (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return results
def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down perception node...")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
if __name__ == '__main__':
    main()