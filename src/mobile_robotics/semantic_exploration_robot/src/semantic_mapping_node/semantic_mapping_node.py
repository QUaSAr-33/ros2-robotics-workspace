#!/usr/bin/env python3
"""
semantic_mapping_node.py
========================
Builds and maintains a semantic map of the environment.

A semantic map answers:  "what object is at what (x, y) in the world?"

This node fuses:
  - Object detections (class, confidence, depth)
  - Robot pose from TF (map → base_link)
  - Occupancy grid from SLAM (for obstacle awareness)

into a persistent dict: object_id → SemanticObject

Subscribes:
  /detection/detections       (DetectionArray)
  /tf                         (TF2 transforms — map → base_link)
  /map                        (nav_msgs/OccupancyGrid)  — from SLAM

Publishes:
  /semantic_map/objects       (SemanticMap)        — full object list
  /semantic_map/markers       (MarkerArray)        — RViz2 visualisation
  /semantic_map/image         (Image)              — top-down 2D map image

Key design decisions:
  - Objects are merged if same class AND within MERGE_DIST_M metres.
  - Observations are confidence-weighted (newer → higher weight).
  - Objects seen fewer than MIN_OBSERVATIONS times are "tentative".
  - Persistent: survives reboots via JSON file (optional).

Parameters:
  merge_dist_m       : float = 1.0    # metres between observations to merge
  min_observations   : int   = 3      # required to be "confirmed"
  save_path          : str   = ""     # "" = don't persist
  publish_rate_hz    : float = 2.0
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, String
from vision_msgs.msg import Detection2DArray


# ── Semantic Object dataclass ─────────────────────────────────────────────────
@dataclass
class SemanticObject:
    object_id:         int
    label:             str
    class_id:          int
    map_x:             float
    map_y:             float
    map_z:             float = 0.0
    confidence_avg:    float = 0.0
    observation_count: int   = 0
    confirmed:         bool  = False

    # Running sums for incremental average
    _conf_sum:  float = field(default=0.0, repr=False)

    def update(self, x: float, y: float, conf: float, alpha: float = 0.3):
        """Exponential moving average update."""
        self.map_x         = alpha * x   + (1 - alpha) * self.map_x
        self.map_y         = alpha * y   + (1 - alpha) * self.map_y
        self._conf_sum    += conf
        self.observation_count += 1
        self.confidence_avg = self._conf_sum / self.observation_count
        self.confirmed      = self.observation_count >= 3


# ── Color palette per class ──────────────────────────────────────────────────
CLASS_COLORS = {
    "person":       (0.0, 1.0, 0.0, 1.0),   # green
    "chair":        (1.0, 0.5, 0.0, 1.0),   # orange
    "couch":        (0.0, 0.5, 1.0, 1.0),   # blue
    "bed":          (0.7, 0.0, 0.7, 1.0),   # purple
    "dining table": (1.0, 1.0, 0.0, 1.0),   # yellow
    "tv":           (0.0, 1.0, 1.0, 1.0),   # cyan
    "door":         (0.8, 0.4, 0.1, 1.0),   # brown
    "bottle":       (0.5, 0.8, 1.0, 1.0),   # light blue
}
DEFAULT_RGBA = (0.8, 0.8, 0.8, 1.0)


# ── Node ─────────────────────────────────────────────────────────────────────
class SemanticMappingNode(Node):

    def __init__(self):
        super().__init__("semantic_mapping_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("merge_dist_m",     1.0)
        self.declare_parameter("min_observations", 3)
        self.declare_parameter("save_path",        "")
        self.declare_parameter("publish_rate_hz",  2.0)
        self.declare_parameter("camera_width",     640)
        self.declare_parameter("memory_lifespan_sec", 120.0)
        self.declare_parameter("stationary_velocity_thresh", 1.5)

        p = lambda n: self.get_parameter(n).value
        self.merge_dist   = p("merge_dist_m")
        self.min_obs      = p("min_observations")
        self.save_path    = p("save_path")
        pub_rate          = p("publish_rate_hz")
        self.cam_width    = int(p("camera_width"))
        self.memory_lifespan = float(p("memory_lifespan_sec"))
        self.stat_thresh  = float(p("stationary_velocity_thresh"))

        # ── State ────────────────────────────────────────────────────────
        self.objects:       Dict[int, SemanticObject] = {}
        self.semantic_memory: Dict[str, dict]         = {}
        self.static_classes  = {"chair", "table", "dining table", "couch", "bed", "tv", "door"}
        self.next_obj_id:   int                       = 1
        self.robot_pose:    Optional[tuple]           = None  # (x, y, yaw)
        self.map_resolution: float                    = 0.05  # m/pixel
        self.map_origin:    tuple                     = (0.0, 0.0)
        self._latest_frame: Optional[np.ndarray]      = None

        # ── Load persisted map ────────────────────────────────────────────
        if self.save_path:
            self._load_map()

        # ── ROS ──────────────────────────────────────────────────────────
        self.bridge = CvBridge()

        # TF listener (map → base_link)
        try:
            import tf2_ros
            self.tf_buffer   = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        except ImportError:
            self.tf_buffer = None
            self.get_logger().warn("tf2_ros not available — robot pose will be (0,0,0)")

        self.sub_tracks  = self.create_subscription(Detection2DArray, "/vision/tracks", self.tracks_callback, 10)
        self.sub_image   = self.create_subscription(Image, "/camera/image_raw", self.image_callback, 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/semantic_map/markers", 10)
        self.pub_image   = self.create_publisher(Image,       "/semantic_map/image",   10)
        self.pub_summary = self.create_publisher(String,      "/semantic/summary",     10)
        self.pub_debug   = self.create_publisher(Image,       "/semantic/debug",       10)

        # Publish on timer
        self.timer = self.create_timer(1.0 / pub_rate, self.publish_all)
        self.cleanup_timer = self.create_timer(5.0, self._maintenance_loop)

        self.get_logger().info("Semantic mapping node ready (World Map + Cognitive Memory).")

    def image_callback(self, msg: Image):
        self._latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def tracks_callback(self, msg: Detection2DArray):
        now = time.time()
        self.robot_pose = self.get_robot_pose()
        active_tids = set()

        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0]
            raw_id = str(hyp.hypothesis.class_id)
            if "|" not in raw_id:
                continue
            class_name, tid = raw_id.rsplit("|", 1)
            active_tids.add(tid)

            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            bw = det.bbox.size_x
            bh = det.bbox.size_y
            area = bw * bh
            vx = hyp.pose.pose.position.x
            vy = hyp.pose.pose.position.y
            depth_m = hyp.pose.pose.position.z if hyp.pose.pose.position.z > 0 else 2.2
            conf = float(hyp.hypothesis.score)

            world_pt = self.detection_to_world({
                "bbox": (cx - bw * 0.5, cy - bh * 0.5, bw, bh),
                "depth_m": depth_m,
                "class_name": class_name,
            })
            if world_pt is not None:
                self.add_observation(class_name, 0, world_pt[0], world_pt[1], conf)

            if cx < self.cam_width * 0.33:
                region = "left"
            elif cx > self.cam_width * 0.66:
                region = "right"
            else:
                region = "center"

            vel_mag = math.hypot(vx, vy)
            motion_state = "stationary" if vel_mag < self.stat_thresh else ("moving_right" if vx > 0 else "moving_left")
            approach_state = "stable"
            if tid in self.semantic_memory:
                prev_area = self.semantic_memory[tid]["bbox_area"]
                ratio = area / max(1.0, prev_area)
                if ratio > 1.05:
                    approach_state = "approaching"
                elif ratio < 0.95:
                    approach_state = "receding"

            mem = self.semantic_memory.setdefault(tid, {
                "class_name": class_name,
                "first_seen": now,
                "observation_count": 0,
                "persistence_score": 0.0,
            })
            mem.update({
                "last_seen": now,
                "observation_count": mem["observation_count"] + 1,
                "persistence_score": min(100.0, mem["persistence_score"] + 4.0),
                "region": region,
                "motion_state": motion_state,
                "approach_state": approach_state,
                "behavior_anomaly": class_name in self.static_classes and motion_state != "stationary",
                "bbox_area": area,
                "last_geom": [cx, cy, bw, bh],
            })

        for tid, mem in self.semantic_memory.items():
            if tid not in active_tids:
                mem["persistence_score"] = max(0.0, mem["persistence_score"] - 0.5)

        self.pub_summary.publish(String(data=json.dumps({
            "timestamp": now,
            "active_entities": len(self.semantic_memory),
            "objects": self.semantic_memory,
        })))

        if self._latest_frame is not None and self.pub_debug.get_subscription_count() > 0:
            self._publish_cognitive_debug(now)

    def _maintenance_loop(self):
        now = time.time()
        stale = [tid for tid, mem in self.semantic_memory.items() if (now - mem["last_seen"]) > self.memory_lifespan]
        for tid in stale:
            del self.semantic_memory[tid]

    def _publish_cognitive_debug(self, now: float):
        img = self._latest_frame.copy()
        h, w = img.shape[:2]
        cv2.line(img, (int(w * 0.33), 0), (int(w * 0.33), h), (220, 220, 220), 1)
        cv2.line(img, (int(w * 0.66), 0), (int(w * 0.66), h), (220, 220, 220), 1)
        for tid, mem in self.semantic_memory.items():
            if (now - mem["last_seen"]) > 2.0:
                continue
            cx, cy, bw, bh = mem["last_geom"]
            x1, y1, x2, y2 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
            color = (255, 0, 255) if mem["behavior_anomaly"] else (0, 255, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img,
                f"{mem['class_name']}|{tid} {mem['region']} P:{mem['persistence_score']:.0f}",
                (x1, max(16, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
        self.pub_debug.publish(self.bridge.cv2_to_imgmsg(img, encoding="bgr8"))

    # ──────────────────────────────────────────────────────────────────
    def add_observation(self, label: str, class_id: int,
                        world_x: float, world_y: float,
                        conf: float):
        """
        Add a detection observation in world coordinates.
        Merges with existing objects if close enough.
        """
        best_id   = None
        best_dist = float("inf")

        for obj_id, obj in self.objects.items():
            if obj.label != label:
                continue
            d = math.hypot(obj.map_x - world_x, obj.map_y - world_y)
            if d < best_dist:
                best_dist = d
                best_id   = obj_id

        if best_id is not None and best_dist < self.merge_dist:
            self.objects[best_id].update(world_x, world_y, conf)
        else:
            obj = SemanticObject(
                object_id=self.next_obj_id,
                label=label,
                class_id=class_id,
                map_x=world_x,
                map_y=world_y,
                confidence_avg=conf,
                observation_count=1,
                _conf_sum=conf,
            )
            self.objects[self.next_obj_id] = obj
            self.next_obj_id += 1

    # ──────────────────────────────────────────────────────────────────
    def get_robot_pose(self) -> tuple:
        """Return (x, y, yaw) of robot in map frame. Falls back to (0,0,0)."""
        if self.tf_buffer is None:
            return (0.0, 0.0, 0.0)
        try:
            import tf2_ros
            from geometry_msgs.msg import TransformStamped
            t: TransformStamped = self.tf_buffer.lookup_transform(
                "map", "base_link", rclpy.time.Time()
            )
            tx = t.transform.translation.x
            ty = t.transform.translation.y
            # Convert quaternion to yaw
            q  = t.transform.rotation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )
            return (tx, ty, yaw)
        except Exception:
            return (0.0, 0.0, 0.0)

    # ──────────────────────────────────────────────────────────────────
    def detection_to_world(self, det: dict) -> Optional[tuple]:
        """
        Project a detection into world (map) coordinates.
        det must have: bbox (x,y,w,h), depth_m, class_name
        Robot pose + camera extrinsics needed for full projection.
        Simplified: assume camera looks forward, robot at ground level.
        """
        if not self.robot_pose:
            self.robot_pose = self.get_robot_pose()

        depth = det.get("depth_m", -1)
        if depth <= 0:
            return None

        rx, ry, ryaw = self.robot_pose

        # Camera is mounted at the robot's centre, looking forward
        # Object at (depth ahead, small lateral offset)
        x1, y1, bw, bh = det["bbox"]
        # Normalised horizontal offset from centre of frame (-0.5..0.5)
        # (We'd need image width here; approximate as 640)
        cx_norm = (x1 + bw / 2 - 320) / 640.0
        bearing  = ryaw + cx_norm * math.radians(60)  # 60° HFOV estimate

        wx = rx + depth * math.cos(bearing)
        wy = ry + depth * math.sin(bearing)
        return (wx, wy)

    # ──────────────────────────────────────────────────────────────────
    def publish_all(self):
        """Publish RViz2 markers + 2D map image."""
        self._publish_markers()
        self._publish_2d_image()

        # Optionally persist
        if self.save_path:
            self._save_map()

    # ──────────────────────────────────────────────────────────────────
    def _publish_markers(self):
        """Publish MarkerArray for RViz2 visualisation."""
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        for obj in self.objects.values():
            if not obj.confirmed:
                continue

            rgba = CLASS_COLORS.get(obj.label, DEFAULT_RGBA)

            # Sphere marker
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp    = now
            m.ns     = "semantic_objects"
            m.id     = obj.object_id
            m.type   = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = obj.map_x
            m.pose.position.y = obj.map_y
            m.pose.position.z = 0.3
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.4
            m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
            ma.markers.append(m)

            # Text label marker
            t = Marker()
            t.header  = m.header
            t.ns      = "semantic_labels"
            t.id      = obj.object_id + 10000
            t.type    = Marker.TEXT_VIEW_FACING
            t.action  = Marker.ADD
            t.pose.position.x = obj.map_x
            t.pose.position.y = obj.map_y
            t.pose.position.z = 0.8
            t.pose.orientation.w = 1.0
            t.scale.z = 0.25
            t.color   = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            t.text    = f"{obj.label}\n#{obj.object_id}"
            ma.markers.append(t)

        self.pub_markers.publish(ma)

    # ──────────────────────────────────────────────────────────────────
    def _publish_2d_image(self):
        """
        Render a top-down 2D semantic map image (800×800 pixels).
        Each object appears as a coloured dot with a label.
        """
        SIZE = 800
        SCALE = 30   # pixels per metre
        img = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

        # Grid lines
        for i in range(0, SIZE, SCALE * 5):
            cv2.line(img, (i, 0), (i, SIZE), (40, 40, 40), 1)
            cv2.line(img, (0, i), (SIZE, i), (40, 40, 40), 1)

        cx, cy = SIZE // 2, SIZE // 2

        # Draw robot
        cv2.circle(img, (cx, cy), 10, (0, 255, 128), -1)
        cv2.putText(img, "robot", (cx + 12, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 128), 1)

        for obj in self.objects.values():
            rgba = CLASS_COLORS.get(obj.label, DEFAULT_RGBA)
            color_bgr = (int(rgba[2]*255), int(rgba[1]*255), int(rgba[0]*255))

            px = int(cx + obj.map_x * SCALE)
            py = int(cy - obj.map_y * SCALE)  # flip y (image coords)

            radius = 8 if obj.confirmed else 4
            cv2.circle(img, (px, py), radius, color_bgr, -1)
            if obj.confirmed:
                cv2.putText(img, obj.label, (px + 10, py + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_bgr, 1, cv2.LINE_AA)

        img_msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        self.pub_image.publish(img_msg)

    # ──────────────────────────────────────────────────────────────────
    def get_summary(self) -> dict:
        """Return summary statistics for the semantic map."""
        confirmed = [o for o in self.objects.values() if o.confirmed]
        by_class  = {}
        for o in confirmed:
            by_class.setdefault(o.label, []).append((o.map_x, o.map_y))
        return {
            "total_objects":     len(self.objects),
            "confirmed_objects": len(confirmed),
            "classes":           list(by_class.keys()),
            "by_class":          {k: len(v) for k, v in by_class.items()},
        }

    # ──────────────────────────────────────────────────────────────────
    def _save_map(self):
        data = {str(k): asdict(v) for k, v in self.objects.items()}
        with open(self.save_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load_map(self):
        if not os.path.exists(self.save_path):
            return
        try:
            with open(self.save_path) as f:
                data = json.load(f)
            for k, v in data.items():
                self.objects[int(k)] = SemanticObject(**v)
            self.get_logger().info(f"Loaded {len(self.objects)} objects from {self.save_path}")
        except Exception as e:
            self.get_logger().warn(f"Could not load map: {e}")


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = SemanticMappingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
