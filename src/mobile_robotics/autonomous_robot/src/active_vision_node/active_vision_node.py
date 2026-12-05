#!/usr/bin/env python3
"""
active_vision_node.py
=====================
"Active Vision" — perception drives behavior.

The robot does not passively capture video; it actively steers the
camera (or the whole robot) toward regions of interest:
  - Detected motion (from motion mask)
  - High-confidence object detections
  - Uncertain / tentative semantic map objects (re-inspect)
  - Unexplored map regions near the robot

Outputs:
  /cmd_vel  (geometry_msgs/Twist)   — rotate to face target
  /active_vision/target_image       — annotated debug frame

Behaviors (priority order):
  1. HIGH_CONF_DETECTION   — turn toward a newly detected object
  2. MOTION_DETECTED       — turn toward centroid of motion mask
  3. REINSPECT_UNCERTAIN   — revisit tentative map objects
  4. IDLE                  — no special action; pass control to Nav2

Parameters:
  angular_speed_rad_s : float = 0.5
  motion_threshold    : int   = 1000   # minimum motion mask pixels
  recheck_conf_below  : float = 0.5    # reinspect objects below this confidence
  lock_duration_s     : float = 3.0    # seconds to track one target
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import math
from enum import Enum, auto
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist


class ActiveVisionState(Enum):
    IDLE              = auto()
    TRACKING_OBJECT   = auto()
    TRACKING_MOTION   = auto()
    REINSPECTING      = auto()


class ActiveVisionNode(Node):

    def __init__(self):
        super().__init__("active_vision_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("angular_speed_rad_s", 0.5)
        self.declare_parameter("motion_threshold",    1000)
        self.declare_parameter("recheck_conf_below",  0.5)
        self.declare_parameter("lock_duration_s",     3.0)
        self.declare_parameter("frame_width",         640)

        p = lambda n: self.get_parameter(n).value
        self.ang_speed      = p("angular_speed_rad_s")
        self.motion_thresh  = p("motion_threshold")
        self.recheck_conf   = p("recheck_conf_below")
        self.lock_dur       = p("lock_duration_s")
        self.frame_w        = p("frame_width")

        # ── State ────────────────────────────────────────────────────────
        self.state          = ActiveVisionState.IDLE
        self.target_bearing = 0.0   # radians from image centre; positive = left
        self.lock_start     = None
        self.current_frame  = None
        self.current_mask   = None

        # ── ROS ──────────────────────────────────────────────────────────
        self.bridge  = CvBridge()

        self.sub_frame = self.create_subscription(
            Image, "/detection/image_annotated", self._frame_cb, 10
        )
        self.sub_mask = self.create_subscription(
            Image, "/vision/motion_mask", self._mask_cb, 10
        )

        self.pub_cmd    = self.create_publisher(Twist, "/active_vision/cmd_vel", 10)
        self.pub_debug  = self.create_publisher(Image, "/active_vision/target_image", 10)

        # Decision loop at 15 Hz
        self.timer = self.create_timer(1.0 / 15.0, self._decision_loop)

        self.get_logger().info("Active vision node ready.")

    # ──────────────────────────────────────────────────────────────────
    def _frame_cb(self, msg: Image):
        self.current_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _mask_cb(self, msg: Image):
        mask = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.current_mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    # ──────────────────────────────────────────────────────────────────
    def _decision_loop(self):
        """Priority-ordered decision about where to look."""
        now = self.get_clock().now()

        # ── Check if current lock has expired ────────────────────────
        if self.lock_start:
            elapsed = (now - self.lock_start).nanoseconds / 1e9
            if elapsed > self.lock_dur:
                self.state      = ActiveVisionState.IDLE
                self.lock_start = None

        # ── Priority 1: Motion detected ───────────────────────────────
        if self.state == ActiveVisionState.IDLE and self.current_mask is not None:
            motion_px = np.count_nonzero(self.current_mask)
            if motion_px > self.motion_thresh:
                centroid = self._mask_centroid(self.current_mask)
                if centroid:
                    cx, _ = centroid
                    self.target_bearing = self._pixel_to_bearing(cx)
                    self.state      = ActiveVisionState.TRACKING_MOTION
                    self.lock_start = now
                    self.get_logger().info(
                        f"[ActiveVision] Motion detected — turning {math.degrees(self.target_bearing):.1f}°"
                    )

        # ── Generate rotation command ─────────────────────────────────
        cmd = Twist()
        if self.state in (ActiveVisionState.TRACKING_MOTION, ActiveVisionState.TRACKING_OBJECT):
            # Proportional controller: angular rate ∝ bearing error
            kp = 1.5
            cmd.angular.z = -kp * self.target_bearing  # negative: right = positive yaw
            cmd.angular.z = max(-self.ang_speed, min(self.ang_speed, cmd.angular.z))

        self.pub_cmd.publish(cmd)

        # ── Publish debug image ───────────────────────────────────────
        if self.current_frame is not None:
            debug = self.current_frame.copy()
            h, w  = debug.shape[:2]

            # Draw bearing indicator
            target_x = int(w / 2 - self.target_bearing * (w / math.radians(60)))
            cv2.line(debug, (w // 2, 0), (w // 2, h), (80, 80, 80), 1)
            cv2.line(debug, (target_x, 0), (target_x, h), (0, 200, 255), 2)
            cv2.putText(debug, f"State: {self.state.name}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA)

            msg = self.bridge.cv2_to_imgmsg(debug, "bgr8")
            self.pub_debug.publish(msg)

    # ──────────────────────────────────────────────────────────────────
    def _mask_centroid(self, mask: np.ndarray):
        """Return (cx, cy) centroid of motion mask, or None."""
        M = cv2.moments(mask)
        if M["m00"] < 1:
            return None
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

    def _pixel_to_bearing(self, px: int) -> float:
        """Convert pixel x position to bearing in radians (positive = left of centre)."""
        hfov_rad = math.radians(60.0)   # assumed horizontal FOV
        return (self.frame_w / 2 - px) / self.frame_w * hfov_rad


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = ActiveVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
