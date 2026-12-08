#!/usr/bin/env python3
"""
object_detection_node.py
=========================
Real-time object detection using YOLOv8 (Ultralytics).

Subscribes:
  /vision/preprocessed  (sensor_msgs/Image)

Publishes:
  /detection/image_annotated  (sensor_msgs/Image)   — frame with bboxes drawn
  /detection/detections       (DetectionArray)      — structured detections

Parameters:
  model_path      : str   = "yolov8n.pt"    # nano = fastest on CPU
  confidence_min  : float = 0.45
  iou_threshold   : float = 0.45
  device          : str   = "cpu"           # "cuda:0" on Jetson
  classes_filter  : list  = []              # empty = all COCO classes
  max_det         : int   = 50
  publish_empty   : bool  = True            # publish even when nothing found

COCO classes of particular interest for indoor mapping:
  0  person      56 chair
  57 couch       58 potted plant
  59 bed         60 dining table
  62 tv          63 laptop
  67 cell phone  72 refrigerator
  73 book        75 clock
  76 vase        79 scissors
  39 bottle      41 cup

Depth estimation:
  If no depth camera is available we estimate depth using the apparent
  bounding-box height and a simple pinhole formula. This is rough but
  good enough for semantic mapping in indoor environments at 0.5–8 m.
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

# These would come from the custom interface package at runtime:
# from autonomous_robot_interfaces.msg import Detection, DetectionArray


# ── Colour palette (COCO class_id → BGR) ────────────────────────────────────
PALETTE = {
    0:  (0,   255, 0),    # person  — green
    56: (255, 128, 0),    # chair   — orange
    57: (0,   128, 255),  # couch   — light blue
    59: (180, 0,   180),  # bed     — purple
    60: (255, 255, 0),    # table   — yellow
    62: (0,   255, 255),  # tv      — cyan
}
DEFAULT_COLOR = (200, 200, 200)

# ── Indoor classes we care most about ────────────────────────────────────────
INDOOR_CLASSES = {0, 56, 57, 58, 59, 60, 62, 63, 67, 39, 41, 72, 73, 75, 76}


class ObjectDetectionNode(Node):

    def __init__(self):
        super().__init__("object_detection_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("model_path",     "/home/admirer/workspace/models/yolo/yolov8n.pt")
        self.declare_parameter("confidence_min", 0.45)
        self.declare_parameter("iou_threshold",  0.45)
        self.declare_parameter("device",         "cpu")
        self.declare_parameter("classes_filter", [])
        self.declare_parameter("max_det",        50)
        self.declare_parameter("publish_empty",  True)
        self.declare_parameter("process_stride", 2)
        self.declare_parameter("fallback_blob_detect", True)

        p = lambda n: self.get_parameter(n).value
        self.conf_min   = p("confidence_min")
        self.iou_thr    = p("iou_threshold")
        self.device     = p("device")
        self.max_det    = p("max_det")
        self.pub_empty  = p("publish_empty")
        self.cl_filter  = p("classes_filter") or None  # None → all
        self.stride     = max(1, int(p("process_stride")))
        self.fallback_blob = bool(p("fallback_blob_detect"))
        self._frames_in = 0

        # ── Load YOLO model ──────────────────────────────────────────────
        self.model = self._load_model(p("model_path"))

        # ── ROS ──────────────────────────────────────────────────────────
        self.bridge = CvBridge()
        self.sub = self.create_subscription(
            Image, "/vision/preprocessed", self.detect_callback, 10
        )
        self.pub_ann  = self.create_publisher(Image,            "/detection/image_annotated", 10)
        self.pub_dbg  = self.create_publisher(Image,            "/vision/debug/detections",   10)
        self.pub_dets = self.create_publisher(Detection2DArray, "/vision/detections",         10)

        # ── Stats ────────────────────────────────────────────────────────
        self._frame_count  = 0
        self._total_det    = 0
        self._t_last_log   = self.get_clock().now()

        self.get_logger().info(f"Object detection node ready — device={self.device}")

    # ──────────────────────────────────────────────────────────────────
    def _load_model(self, model_path: str):
        """
        Load YOLOv8 with graceful fallback.
        Install: pip install ultralytics
        """
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)
            model.to(self.device)
            self.get_logger().info(f"YOLO model loaded: {model_path}")
            return model
        except ImportError:
            self.get_logger().error(
                "Ultralytics not installed. Run: pip install ultralytics"
            )
            return None
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            return None

    # ──────────────────────────────────────────────────────────────────
    def _detect_fallback_blobs(self, frame: np.ndarray) -> list[dict]:
        """Fallback color-obstacle detection when YOLO returns no COCO hits."""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_sat = cv2.inRange(hsv, np.array([0, 90, 60]), np.array([180, 255, 255]))
        kernel = np.ones((5, 5), np.uint8)
        mask_sat = cv2.morphologyEx(mask_sat, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask_sat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 600:
                continue
            x1, y1, bw, bh = cv2.boundingRect(cnt)
            depth_m = self._estimate_depth(99, bh, h)
            blobs.append({
                "class_id": 99,
                "class_name": "obstacle",
                "confidence": min(0.95, 0.55 + area / 20000.0),
                "bbox": (x1, y1, bw, bh),
                "depth_m": depth_m,
            })
        return blobs[:self.max_det]

    # ──────────────────────────────────────────────────────────────────
    def detect_callback(self, msg: Image):
        self._frames_in += 1
        if self._frames_in % self.stride != 0:
            return

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w  = frame.shape[:2]

        # ── Run YOLO inference ────────────────────────────────────────
        results = None
        if self.model is not None:
            results = self.model.predict(
                source=frame,
                conf=self.conf_min,
                iou=self.iou_thr,
                classes=self.cl_filter,
                max_det=self.max_det,
                verbose=False,
            )

        detections = []
        annotated   = frame.copy()

        if results and len(results[0].boxes) > 0:
            boxes  = results[0].boxes
            names  = results[0].names

            for box in boxes:
                cls_id     = int(box.cls[0])
                conf       = float(box.conf[0])
                class_name = names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bw, bh = x2 - x1, y2 - y1
                depth_m = self._estimate_depth(cls_id, bh, h)
                detections.append({
                    "class_id":   cls_id,
                    "class_name": class_name,
                    "confidence": conf,
                    "bbox":       (x1, y1, bw, bh),
                    "depth_m":    depth_m,
                })

        if not detections and self.fallback_blob:
            detections = self._detect_fallback_blobs(frame)

        det_array = Detection2DArray()
        det_array.header = msg.header

        for det in detections:
            x1, y1, bw, bh = det["bbox"]
            x2, y2 = x1 + bw, y1 + bh
            cls_id = det["class_id"]
            class_name = det["class_name"]
            conf = det["confidence"]
            depth_m = det["depth_m"]

            det_msg = Detection2D()
            det_msg.header = msg.header
            det_msg.bbox.center.position.x = float(x1 + bw * 0.5)
            det_msg.bbox.center.position.y = float(y1 + bh * 0.5)
            det_msg.bbox.size_x = float(bw)
            det_msg.bbox.size_y = float(bh)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = f"{class_name}:{cls_id}"
            hyp.hypothesis.score = float(conf)
            hyp.pose.pose.position.z = float(depth_m)
            det_msg.results.append(hyp)
            det_array.detections.append(det_msg)

            # ── Draw annotation ──────────────────────────────────
            color = PALETTE.get(cls_id, DEFAULT_COLOR)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {conf:.2f}"
            if depth_m > 0:
                label += f"  {depth_m:.1f}m"

            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - lh - 8), (x1 + lw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        self.pub_dets.publish(det_array)

        # ── Publish annotated frame ───────────────────────────────────
        if detections or self.pub_empty:
            ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            ann_msg.header = msg.header
            self.pub_ann.publish(ann_msg)
            if self.pub_dbg.get_subscription_count() > 0:
                self.pub_dbg.publish(ann_msg)

        # ── Log stats every 5 s ───────────────────────────────────────
        self._frame_count += 1
        self._total_det   += len(detections)
        now = self.get_clock().now()
        dt  = (now - self._t_last_log).nanoseconds / 1e9
        if dt >= 5.0:
            fps = self._frame_count / dt
            self.get_logger().info(
                f"Detection — {fps:.1f} FPS | {self._total_det} objects this window"
            )
            self._frame_count = 0
            self._total_det   = 0
            self._t_last_log  = now

    # ──────────────────────────────────────────────────────────────────
    def _estimate_depth(self, cls_id: int, bbox_h_px: int, frame_h: int) -> float:
        """
        Very rough depth estimate from apparent height.
        real_height_m / depth_m = bbox_h_px / frame_h  (normalised)
        depth_m ≈ real_height_m * frame_h / bbox_h_px  (focal length ≈ frame_h * 1.2)

        Known average heights (metres):
        """
        REAL_HEIGHTS = {
            0:  1.70,   # person
            56: 0.90,   # chair
            57: 0.85,   # couch seat height
            59: 0.60,   # bed height
            60: 0.75,   # table
            62: 0.45,   # tv (diagonal / 2)
        }
        rh = REAL_HEIGHTS.get(cls_id, 0.5)
        if bbox_h_px <= 0:
            return -1.0
        focal_px = frame_h * 1.2   # rough estimate
        return round(rh * focal_px / bbox_h_px, 2)


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
