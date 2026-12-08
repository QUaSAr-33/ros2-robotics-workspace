#!/usr/bin/env python3
"""
camera_node.py
==============
ROS2 node that captures frames from a webcam (or RTSP/video file)
and publishes them on:
  /camera/image_raw          (sensor_msgs/Image)
  /camera/image_compressed   (sensor_msgs/CompressedImage)
  /camera/camera_info        (sensor_msgs/CameraInfo)

Supports:
  - USB webcam (default)
  - Depth camera via OpenCV (simulated depth from stereo or single cam)
  - RTSP streams (e.g. IP cameras)
  - Pre-recorded video files (for simulation / testing)

Parameters (ROS2):
  device_id   : int   = 0       USB camera device index
  video_file  : str   = ""      Path to video file (overrides device_id)
  rtsp_url    : str   = ""      RTSP URL (overrides device_id)
  width       : int   = 640
  height      : int   = 480
  fps         : int   = 30
  frame_id    : str   = "camera_link"
  flip_h      : bool  = False   Horizontal flip
  flip_v      : bool  = False   Vertical flip
"""

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

import cv2
import numpy as np

from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from std_msgs.msg import Header
from cv_bridge import CvBridge
import time


class CameraNode(Node):
    """Publishes camera frames as ROS2 image messages."""

    def __init__(self):
        super().__init__("camera_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("device_id",  0)
        self.declare_parameter("video_file", "")
        self.declare_parameter("rtsp_url",   "")
        self.declare_parameter("synthetic",  False)
        self.declare_parameter("width",      640)
        self.declare_parameter("height",     480)
        self.declare_parameter("fps",        30)
        self.declare_parameter("frame_id",   "camera_link")
        self.declare_parameter("flip_h",     False)
        self.declare_parameter("flip_v",     False)

        self.device_id  = self.get_parameter("device_id").value
        self.video_file = self.get_parameter("video_file").value
        self.rtsp_url   = self.get_parameter("rtsp_url").value
        self.use_synthetic = bool(self.get_parameter("synthetic").value)
        self.width      = self.get_parameter("width").value
        self.height     = self.get_parameter("height").value
        self.fps        = self.get_parameter("fps").value
        self.frame_id   = self.get_parameter("frame_id").value
        self.flip_h     = self.get_parameter("flip_h").value
        self.flip_v     = self.get_parameter("flip_v").value

        # ── Publishers ───────────────────────────────────────────────────
        self.pub_raw  = self.create_publisher(Image,           "/camera/image_raw",        10)
        self.pub_gray = self.create_publisher(Image,           "/camera/image_gray",       10)
        self.pub_comp = self.create_publisher(CompressedImage, "/camera/image_compressed",  10)
        self.pub_info = self.create_publisher(CameraInfo,      "/camera/camera_info",       10)
        self.pub_rgb_info = self.create_publisher(CameraInfo,  "/camera/rgb/camera_info",   10)

        # ── Internals ────────────────────────────────────────────────────
        self.bridge   = CvBridge()
        self.synth_idx = 0
        self.fail_count = 0
        self.cap      = None if self.use_synthetic else self._open_capture()
        self.frame_no = 0

        # ── Timer ────────────────────────────────────────────────────────
        period = 1.0 / self.fps
        self.timer = self.create_timer(period, self.publish_frame)
        self.get_logger().info(
            f"Camera node started — {self.width}×{self.height} @ {self.fps} FPS"
        )

    # ──────────────────────────────────────────────────────────────────
    def _open_capture(self) -> cv2.VideoCapture:
        """Open the appropriate video source."""
        if self.rtsp_url:
            src = self.rtsp_url
        elif self.video_file:
            src = self.video_file
        else:
            src = self.device_id

        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.get_logger().warn(f"Cannot open video source {src}; falling back to synthetic stream.")
            self.use_synthetic = True
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS,          self.fps)
        return cap

    def _generate_synthetic_frame(self):
        t = self.synth_idx
        self.synth_idx += 1
        frame = np.full((self.height, self.width, 3), 110, dtype=np.uint8)
        horizon = self.height // 2
        frame[horizon:, :] = (70, 72, 76)
        cv2.line(frame, (0, horizon), (self.width // 2, horizon - 40), (160, 160, 160), 2)
        cv2.line(frame, (self.width, horizon), (self.width // 2, horizon - 40), (160, 160, 160), 2)
        cx = int(self.width * 0.5 + 150 * np.sin(t * 0.06))
        cy = int(self.height * 0.65)
        cv2.rectangle(frame, (cx - 40, cy - 50), (cx + 40, cy + 50), (20, 40, 210), -1)
        ox = int(self.width * 0.25 + 35 * np.cos(t * 0.03))
        cv2.circle(frame, (ox, int(self.height * 0.62)), 26, (25, 175, 45), -1)
        return frame

    # ──────────────────────────────────────────────────────────────────
    def publish_frame(self):
        if self.use_synthetic or self.cap is None:
            frame = self._generate_synthetic_frame()
        else:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                if self.video_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.fail_count += 1
                    if self.fail_count > 10:
                        self.get_logger().warn("Capture failed repeatedly; switching to synthetic stream.")
                        self.use_synthetic = True
                    return
            self.fail_count = 0
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

        # ── Flip ─────────────────────────────────────────────────────
        if self.flip_h and self.flip_v:
            frame = cv2.flip(frame, -1)
        elif self.flip_h:
            frame = cv2.flip(frame, 1)
        elif self.flip_v:
            frame = cv2.flip(frame, 0)

        now = self.get_clock().now().to_msg()
        header = Header(stamp=now, frame_id=self.frame_id)

        # ── Raw image ────────────────────────────────────────────────
        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header = header
        self.pub_raw.publish(img_msg)

        if self.pub_gray.get_subscription_count() > 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_msg = self.bridge.cv2_to_imgmsg(gray, encoding="mono8")
            gray_msg.header = header
            self.pub_gray.publish(gray_msg)

        # ── Compressed image (JPEG, quality 85) ──────────────────────
        if self.pub_comp.get_subscription_count() > 0:
            comp_msg = CompressedImage()
            comp_msg.header = header
            comp_msg.format = "jpeg"
            comp_msg.data   = np.array(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).tobytes()
            self.pub_comp.publish(comp_msg)

        # ── Camera info (default pinhole calibration) ─────────────────
        info = self._make_camera_info(header)
        self.pub_info.publish(info)
        self.pub_rgb_info.publish(info)

        self.frame_no += 1

    # ──────────────────────────────────────────────────────────────────
    def _make_camera_info(self, header: Header) -> CameraInfo:
        """
        Build a basic pinhole CameraInfo message.
        Replace fx/fy/cx/cy with your real calibration values.
        """
        fx = self.width * 1.2    # rough focal length estimate
        fy = fx
        cx = self.width  / 2.0
        cy = self.height / 2.0

        info = CameraInfo()
        info.header = header
        info.width  = self.width
        info.height = self.height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]   # no distortion
        info.k = [fx, 0.0, cx,
                  0.0, fy, cy,
                  0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0,
                  0.0, 1.0, 0.0,
                  0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0,
                  0.0, fy, cy, 0.0,
                  0.0, 0.0, 1.0, 0.0]
        return info

    # ──────────────────────────────────────────────────────────────────
    def destroy_node(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
