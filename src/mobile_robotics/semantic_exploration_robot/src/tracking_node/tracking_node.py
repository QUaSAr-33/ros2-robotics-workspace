#!/usr/bin/env python3
"""
tracking_node.py
================
Multi-Object Tracking (MOT) node.

Assigns persistent track IDs to detections across frames using a
Kalman Filter + Hungarian Algorithm approach (a simplified SORT).

Subscribes:
  /detection/detections  (DetectionArray)
  /detection/image_annotated (Image) — draws track IDs on top

Publishes:
  /tracking/tracks          (DetectionArray)    — detections with track_id set
  /tracking/image_annotated (Image)             — frame with tracks drawn

Algorithm (SORT-lite):
  1. Predict track positions with Kalman Filter
  2. Compute IoU cost matrix between predictions and new detections
  3. Solve assignment with Hungarian algorithm (scipy)
  4. Update matched tracks; spawn new tracks; kill stale tracks

Parameters:
  max_age        : int   = 30     # frames before track is deleted
  min_hits       : int   = 3      # frames before track is confirmed
  iou_threshold  : float = 0.3    # minimum IoU to consider a match
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from collections import defaultdict


# ── Kalman Filter for 2D bounding box ────────────────────────────────────────
class BBoxKalman:
    """
    Tracks [cx, cy, area, aspect_ratio] with velocity.
    State: [cx, cy, area, aspect, vcx, vcy, varea]
    """
    def __init__(self, bbox):
        # bbox: (x1, y1, w, h)
        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)
        self.kf.transitionMatrix  = np.eye(7, dtype=np.float32)
        # Add velocity terms
        for i in range(4):
            self.kf.transitionMatrix[i, i + 3] = 1.0

        self.kf.processNoiseCov     = np.eye(7, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost        = np.eye(7, dtype=np.float32)

        x1, y1, w, h = bbox
        cx, cy   = x1 + w / 2, y1 + h / 2
        area     = float(w * h)
        aspect   = float(w) / float(h) if h else 1.0

        self.kf.statePost = np.array(
            [cx, cy, area, aspect, 0, 0, 0], dtype=np.float32
        ).reshape(-1, 1)

    def predict(self):
        self.kf.predict()
        return self._state_to_bbox()

    def update(self, bbox):
        self.kf.predict()
        x1, y1, w, h = bbox
        cx, cy   = x1 + w / 2, y1 + h / 2
        area     = float(w * h)
        aspect   = float(w) / float(h) if h else 1.0
        meas = np.array([cx, cy, area, aspect], dtype=np.float32).reshape(-1, 1)
        self.kf.correct(meas)
        return self._state_to_bbox()

    def _state_to_bbox(self):
        s = self.kf.statePost.flatten()
        cx, cy, area, asp = s[0], s[1], max(s[2], 1), max(s[3], 0.01)
        w = np.sqrt(area * asp)
        h = area / w
        return (int(cx - w / 2), int(cy - h / 2), int(w), int(h))


# ── Track object ─────────────────────────────────────────────────────────────
class Track:
    _next_id = 1

    def __init__(self, bbox, class_id, class_name, conf, depth_m=-1.0, hist=None):
        self.id         = Track._next_id
        Track._next_id += 1
        self.kf         = BBoxKalman(bbox)
        self.class_id   = class_id
        self.class_name = class_name
        self.conf       = conf
        self.depth_m    = depth_m
        self.hist       = hist
        self.age        = 1
        self.hits       = 1
        self.time_since_update = 0
        self.bbox       = bbox   # (x1, y1, w, h)

    def predict(self):
        self.bbox = self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox, conf, depth_m=-1.0, hist=None):
        self.bbox = self.kf.update(bbox)
        self.conf = conf
        if depth_m > 0:
            self.depth_m = depth_m
        if hist is not None:
            if self.hist is None:
                self.hist = hist
            else:
                self.hist = 0.8 * self.hist + 0.2 * hist
        self.hits += 1
        self.time_since_update = 0

    @property
    def velocity(self) -> tuple[float, float]:
        s = self.kf.kf.statePost.flatten()
        return (float(s[4]), float(s[5]))

    @property
    def confirmed(self) -> bool:
        return self.hits >= 3


# ── IoU helpers ──────────────────────────────────────────────────────────────
def bbox_iou(a, b) -> float:
    """IoU between two (x1, y1, w, h) boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def extract_hsv_histogram(frame: np.ndarray, bbox: tuple) -> np.ndarray | None:
    """Extract normalized Hue histogram from (x, y, w, h) ROI for ReID matching."""
    if frame is None:
        return None
    fh, fw = frame.shape[:2]
    x, y, w, h = bbox
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(fw, int(x + w)), min(fh, int(y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


# ── Hungarian assignment (simple greedy fallback if scipy unavailable) ────────
def hungarian_assign(cost_matrix, threshold=0.3):
    """Returns (matched, unmatched_dets, unmatched_trks)."""
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    except ImportError:
        # Greedy fallback: pick lowest-cost pair repeatedly
        row_ind, col_ind = [], []
        used_r, used_c  = set(), set()
        flat = [(cost_matrix[r, c], r, c)
                for r in range(cost_matrix.shape[0])
                for c in range(cost_matrix.shape[1])]
        for cost, r, c in sorted(flat):
            if r not in used_r and c not in used_c:
                row_ind.append(r); col_ind.append(c)
                used_r.add(r);      used_c.add(c)

    matched, unmatched_dets, unmatched_trks = [], [], []
    assigned_dets = set()
    assigned_trks = set()

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= threshold:
            matched.append((r, c))
            assigned_dets.add(r)
            assigned_trks.add(c)

    unmatched_dets = [i for i in range(cost_matrix.shape[0]) if i not in assigned_dets]
    unmatched_trks = [i for i in range(cost_matrix.shape[1]) if i not in assigned_trks]
    return matched, unmatched_dets, unmatched_trks


# ── Tracking Node ─────────────────────────────────────────────────────────────
class TrackingNode(Node):

    def __init__(self):
        super().__init__("tracking_node")

        self.declare_parameter("max_age",           30)
        self.declare_parameter("min_hits",          2)
        self.declare_parameter("iou_threshold",     0.25)
        self.declare_parameter("appearance_weight", 0.3)

        self.max_age    = int(self.get_parameter("max_age").value)
        self.min_hits   = int(self.get_parameter("min_hits").value)
        self.iou_thr    = float(self.get_parameter("iou_threshold").value)
        self.app_weight = float(self.get_parameter("appearance_weight").value)

        self.tracks: list[Track] = []
        self.bridge = CvBridge()
        self._latest_frame: np.ndarray | None = None

        self.sub_cam = self.create_subscription(
            Image, "/camera/image_raw", self.raw_callback, 10
        )
        self.sub_dets = self.create_subscription(
            Detection2DArray, "/vision/detections", self.dets_callback, 10
        )
        self.sub_img = self.create_subscription(
            Image, "/detection/image_annotated", self.image_callback, 10
        )

        self.pub_tracks = self.create_publisher(Detection2DArray, "/vision/tracks", 10)
        self.pub_img = self.create_publisher(Image, "/tracking/image_annotated", 10)
        self.pub_dbg = self.create_publisher(Image, "/vision/debug/tracks", 10)

        self.get_logger().info("Tracking node ready (SORT-lite + HSV ReID).")

    def raw_callback(self, msg: Image):
        self._latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    # ──────────────────────────────────────────────────────────────────
    def update(self, detections: list[dict], frame: np.ndarray | None = None):
        """
        Core tracking update.
        detections: list of {class_id, class_name, confidence, bbox:(x,y,w,h)}
        Returns: list of confirmed Track objects
        """
        for t in self.tracks:
            t.predict()

        if not detections:
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            return [t for t in self.tracks if t.hits >= self.min_hits]

        det_hists = [
            d.get("hist") if d.get("hist") is not None else extract_hsv_histogram(frame, d["bbox"])
            for d in detections
        ]

        n_det = len(detections)
        n_trk = len(self.tracks)
        cost  = np.ones((n_det, n_trk))

        for i, det in enumerate(detections):
            for j, trk in enumerate(self.tracks):
                if det["class_id"] != trk.class_id:
                    continue
                iou_cost = 1.0 - bbox_iou(det["bbox"], trk.bbox)
                app_cost = 0.0
                if det_hists[i] is not None and trk.hist is not None:
                    app_cost = float(cv2.compareHist(trk.hist, det_hists[i], cv2.HISTCMP_BHATTACHARYYA))
                cost[i, j] = (1.0 - self.app_weight) * iou_cost + self.app_weight * app_cost

        matched, unmatched_dets, unmatched_trks = hungarian_assign(
            cost, (1.0 - self.iou_thr) + self.app_weight
        )

        for det_i, trk_j in matched:
            d = detections[det_i]
            self.tracks[trk_j].update(
                d["bbox"], d["confidence"], d.get("depth_m", -1.0), det_hists[det_i]
            )

        for det_i in unmatched_dets:
            d = detections[det_i]
            self.tracks.append(Track(
                d["bbox"], d["class_id"], d["class_name"], d["confidence"],
                depth_m=d.get("depth_m", -1.0), hist=det_hists[det_i],
            ))

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return [t for t in self.tracks if t.hits >= self.min_hits]

    def dets_callback(self, msg: Detection2DArray):
        detections = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0]
            raw_cls = str(hyp.hypothesis.class_id)
            if ":" in raw_cls:
                cname, cid_s = raw_cls.rsplit(":", 1)
                cls_id = int(cid_s) if cid_s.lstrip("-").isdigit() else 99
            else:
                cname, cls_id = raw_cls, 99
            bw = det.bbox.size_x
            bh = det.bbox.size_y
            x1 = det.bbox.center.position.x - bw * 0.5
            y1 = det.bbox.center.position.y - bh * 0.5
            detections.append({
                "class_id": cls_id,
                "class_name": cname,
                "confidence": float(hyp.hypothesis.score),
                "bbox": (x1, y1, bw, bh),
                "depth_m": float(hyp.pose.pose.position.z),
            })

        confirmed = self.update(detections, self._latest_frame)

        out = Detection2DArray()
        out.header = msg.header
        for trk in confirmed:
            if trk.time_since_update > 5:
                continue
            x, y, w, h = trk.bbox
            vx, vy = trk.velocity
            dmsg = Detection2D()
            dmsg.header = msg.header
            dmsg.bbox.center.position.x = float(x + w * 0.5)
            dmsg.bbox.center.position.y = float(y + h * 0.5)
            dmsg.bbox.size_x = float(w)
            dmsg.bbox.size_y = float(h)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = f"{trk.class_name}|{trk.id}"
            hyp.hypothesis.score = float(trk.conf)
            hyp.pose.pose.position.x = float(vx)
            hyp.pose.pose.position.y = float(vy)
            hyp.pose.pose.position.z = float(trk.depth_m)
            dmsg.results.append(hyp)
            out.detections.append(dmsg)

        self.pub_tracks.publish(out)

    # ──────────────────────────────────────────────────────────────────
    def image_callback(self, msg: Image):
        """Draw track IDs on the incoming annotated image."""
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        for trk in self.tracks:
            if trk.hits < self.min_hits:
                continue
            x, y, w, h = trk.bbox
            color = (0, 165, 255) if trk.time_since_update > 0 else (0, 220, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{trk.class_name}#{trk.id}"
            if trk.depth_m > 0:
                label += f" {trk.depth_m:.1f}m"
            cv2.putText(frame, label, (x, max(16, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame, (cx, cy), 4, color, -1)

        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        out_msg.header = msg.header
        self.pub_img.publish(out_msg)
        if self.pub_dbg.get_subscription_count() > 0:
            self.pub_dbg.publish(out_msg)


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
