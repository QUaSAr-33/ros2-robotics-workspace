import json
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class FeatureDetectionNode(Node):
    """Detects salient colored/moving objects and ORB keypoints in camera frames."""

    def __init__(self):
        super().__init__('feature_detection_node')

        self.declare_parameter('min_area', 250.0)
        self.min_area = float(self.get_parameter('min_area').value)
        self.bridge = CvBridge()
        self.orb = cv2.ORB_create(nfeatures=150)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.img_sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, qos)
        self.motion_sub = self.create_subscription(Image, '/camera/motion_mask', self.motion_callback, qos)

        self.det_pub = self.create_publisher(Detection2DArray, '/vision/detections', qos)
        self.json_pub = self.create_publisher(String, '/vision/detections_json', 10)
        self.debug_pub = self.create_publisher(Image, '/vision/detection_debug', qos)

        self.latest_motion = None
        self.get_logger().info('FeatureDetectionNode started.')

    def motion_callback(self, msg: Image):
        try:
            self.latest_motion = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        except Exception:
            pass

    def _detect_color_targets(self, hsv, lower, upper, label):
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            found.append((label, x + w * 0.5, y + h * 0.5, float(w), float(h), min(0.99, 0.6 + area / 10000.0)))
        return found

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        raw_dets = []
        raw_dets.extend(self._detect_color_targets(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]), 'red_object'))
        raw_dets.extend(self._detect_color_targets(hsv, np.array([95, 100, 70]), np.array([130, 255, 255]), 'blue_object'))

        if not raw_dets and self.latest_motion is not None:
            contours, _ = cv2.findContours(self.latest_motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area >= self.min_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    raw_dets.append(('moving_region', x + w * 0.5, y + h * 0.5, float(w), float(h), 0.75))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints = self.orb.detect(gray, None)

        det_array = Detection2DArray()
        det_array.header = msg.header
        json_list = []

        for label, cx, cy, w, h, conf in raw_dets:
            d = Detection2D()
            d.header = msg.header
            d.bbox.center.position.x = float(cx)
            d.bbox.center.position.y = float(cy)
            d.bbox.size_x = float(w)
            d.bbox.size_y = float(h)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = label
            hyp.hypothesis.score = float(conf)
            d.results.append(hyp)
            det_array.detections.append(d)
            json_list.append({
                'label': label,
                'cx': round(cx, 1),
                'cy': round(cy, 1),
                'w': round(w, 1),
                'h': round(h, 1),
                'conf': round(conf, 3),
            })

        self.det_pub.publish(det_array)
        self.json_pub.publish(String(data=json.dumps({
            'keypoints': len(keypoints),
            'count': len(json_list),
            'detections': json_list,
        })))

        if self.debug_pub.get_subscription_count() > 0:
            dbg = cv2.drawKeypoints(frame, keypoints[:50], None, color=(0, 255, 255))
            for item in json_list:
                x1 = int(item['cx'] - item['w'] / 2)
                y1 = int(item['cy'] - item['h'] / 2)
                x2 = int(item['cx'] + item['w'] / 2)
                y2 = int(item['cy'] + item['h'] / 2)
                cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(dbg, item['label'], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            dbg_msg = self.bridge.cv2_to_imgmsg(dbg, encoding='bgr8')
            dbg_msg.header = msg.header
            self.debug_pub.publish(dbg_msg)


def main(args=None):
    rclpy.init(args=args)
    node = FeatureDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
