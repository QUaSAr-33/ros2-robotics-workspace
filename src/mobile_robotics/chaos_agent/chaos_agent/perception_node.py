import rclpy
from rclpy.node import Node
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
        self.subscription =self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )
        self.image_pub = self.create_publisher(Image, '/detections', 10)
        self.data_pub = self.create_publisher(String, '/data', 10)
        self.bridge = CvBridge()
        weights = '/home/admirer/workspace/models/yolo/yolov8n.pt'
        self.model = YOLO(weights if os.path.exists(weights) else 'yolov8n.pt')
        self.frame_count = 0  # for throttling
        self.get_logger().info("Perception Node Started")
    def image_callback(self, msg):
        self.frame_count += 1
        if self.frame_count % 2 != 0:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w, _ = frame.shape
        detections = []
        results = self.model(frame, verbose=False)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if cls == 0:  # person
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    detections.append({
                        "type": "person",
                        "x": cx / w,
                        "y": cy / h,
                        "conf": conf
                    })
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + \
                   cv2.inRange(hsv, lower_red2, upper_red2)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        detections += self.process_color(mask_red, frame, "red_ball", (0, 0, 255), w, h)
        detections += self.process_color(mask_yellow, frame, "yellow_ball", (0, 255, 255), w, h)
        annotated_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        self.image_pub.publish(annotated_msg)
        data_msg = String()
        data_msg.data = json.dumps(detections)
        self.data_pub.publish(data_msg)
    def process_color(self, mask, frame, label, color, w, h):
        results = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500:
                x, y, bw, bh = cv2.boundingRect(cnt)
                cx = (x + bw) // 2
                cy = (y + bh) // 2
                results.append({
                    "type": label,
                    "x": cx / w,
                    "y": cy / h,
                    "conf": 1.0
                })
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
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