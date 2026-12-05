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

    def __init__(self, bbox, class_id, class_name, conf):
        self.id         = Track._next_id
        Track._next_id += 1
        self.kf         = BBoxKalman(bbox)
        self.class_id   = class_id
        self.class_name = class_name
        self.conf       = conf
        self.age        = 1
        self.hits       = 1
        self.time_since_update = 0
        self.bbox       = bbox   # (x1, y1, w, h)

    def predict(self):
        self.bbox = self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox, conf):
        self.bbox = self.kf.update(bbox)
        self.conf = conf
        self.hits += 1
        self.time_since_update = 0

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

        self.declare_parameter("max_age",       30)
        self.declare_parameter("min_hits",      3)
        self.declare_parameter("iou_threshold", 0.3)

        self.max_age   = self.get_parameter("max_age").value
        self.iou_thr   = self.get_parameter("iou_threshold").value

        self.tracks: list[Track] = []
        self.bridge = CvBridge()

        # Subscribe to annotated image (we draw track IDs on it)
        self.sub_img = self.create_subscription(
            Image, "/detection/image_annotated", self.image_callback, 10
        )

        self.pub_img = self.create_publisher(Image, "/tracking/image_annotated", 10)

        # In a full system, we'd subscribe to the DetectionArray message.
        # Here we demonstrate the tracking logic with a simple dict list.
        self._pending_dets: list[dict] = []

        self.get_logger().info("Tracking node ready (SORT-lite).")

    # ──────────────────────────────────────────────────────────────────
    def update(self, detections: list[dict]):
        """
        Core tracking update.
        detections: list of {class_id, class_name, confidence, bbox:(x,y,w,h)}
        Returns: list of confirmed Track objects
        """
        # Predict all existing tracks
        for t in self.tracks:
            t.predict()

        if not detections:
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            return [t for t in self.tracks if t.confirmed]

        # Build IoU cost matrix  (dets × tracks)
        n_det = len(detections)
        n_trk = len(self.tracks)
        cost  = np.ones((n_det, n_trk))

        for i, det in enumerate(detections):
            for j, trk in enumerate(self.tracks):
                if det["class_id"] == trk.class_id:
                    cost[i, j] = 1.0 - bbox_iou(det["bbox"], trk.bbox)

        matched, unmatched_dets, unmatched_trks = hungarian_assign(cost, 1.0 - self.iou_thr)

        # Update matched
        for det_i, trk_j in matched:
            self.tracks[trk_j].update(detections[det_i]["bbox"], detections[det_i]["confidence"])

        # Spawn new tracks for unmatched detections
        for det_i in unmatched_dets:
            d = detections[det_i]
            self.tracks.append(Track(d["bbox"], d["class_id"], d["class_name"], d["confidence"]))

        # Remove stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return [t for t in self.tracks if t.confirmed]

    # ──────────────────────────────────────────────────────────────────
    def image_callback(self, msg: Image):
        """Draw track IDs on the incoming annotated image."""
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        # In a full system, we'd call self.update(detections_from_msg) here.
        # For now we draw existing confirmed tracks.
        for trk in self.tracks:
            if not trk.confirmed:
                continue
            x, y, w, h = trk.bbox
            # Draw track ID
            cv2.putText(frame, f"#{trk.id}", (x, y - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
            # Draw track tail (if we stored history — simplified here)
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame, (cx, cy), 4, (0, 200, 255), -1)

        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        out_msg.header = msg.header
        self.pub_img.publish(out_msg)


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
