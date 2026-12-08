#!/usr/bin/env python3
"""
vision_preprocessing_node.py
=============================
Classical computer-vision preprocessing pipeline.

Subscribes:
  /camera/image_raw  (sensor_msgs/Image)

Publishes:
  /vision/preprocessed       (sensor_msgs/Image)  — cleaned frame
  /vision/motion_mask        (sensor_msgs/Image)  — binary motion map
  /vision/optical_flow       (sensor_msgs/Image)  — dense optical flow viz
  /vision/edge_map           (sensor_msgs/Image)  — Canny edge map
  /vision/roi_candidates     (sensor_msgs/Image)  — bounding rects of motion ROIs

Pipeline stages (all toggleable via parameters):
  1. Resize / crop
  2. Colour space conversion + histogram equalisation
  3. Gaussian denoising
  4. Background subtraction (MOG2) → motion mask
  5. Morphological cleanup of mask
  6. Contour / ROI detection
  7. Dense optical flow (Farneback)
  8. Canny edge detection

Parameters:
  enable_motion_detect  : bool  = True
  enable_optical_flow   : bool  = True
  enable_edge_detect    : bool  = True
  blur_kernel           : int   = 5
  canny_low             : int   = 50
  canny_high            : int   = 150
  min_contour_area      : int   = 500   # pixels²
  bg_history            : int   = 500
  bg_var_threshold      : float = 16.0
  learning_rate         : float = 0.005
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Header


class VisionPreprocessingNode(Node):

    def __init__(self):
        super().__init__("vision_preprocessing_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("enable_motion_detect", True)
        self.declare_parameter("enable_optical_flow",  True)
        self.declare_parameter("enable_edge_detect",   True)
        self.declare_parameter("blur_kernel",          5)
        self.declare_parameter("canny_low",            50)
        self.declare_parameter("canny_high",           150)
        self.declare_parameter("min_contour_area",     500)
        self.declare_parameter("bg_history",           500)
        self.declare_parameter("bg_var_threshold",     16.0)
        self.declare_parameter("learning_rate",        0.005)
        self.declare_parameter("filter_type",          "gaussian")
        self.declare_parameter("use_clahe",            True)
        self.declare_parameter("clahe_clip_limit",     2.0)
        self.declare_parameter("clahe_tile_grid",      8)

        p = lambda name: self.get_parameter(name).value
        self.en_motion = p("enable_motion_detect")
        self.en_flow   = p("enable_optical_flow")
        self.en_edge   = p("enable_edge_detect")
        self.blur_k    = p("blur_kernel")
        self.c_low     = p("canny_low")
        self.c_high    = p("canny_high")
        self.min_area  = p("min_contour_area")
        self.lr        = p("learning_rate")
        self.filter_type = str(p("filter_type"))
        self.use_clahe = bool(p("use_clahe"))
        grid = max(2, int(p("clahe_tile_grid")))
        self.clahe = cv2.createCLAHE(
            clipLimit=float(p("clahe_clip_limit")),
            tileGridSize=(grid, grid),
        )

        # ── Background subtractor ────────────────────────────────────────
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=p("bg_history"),
            varThreshold=p("bg_var_threshold"),
            detectShadows=False,
        )

        # ── Optical flow state ───────────────────────────────────────────
        self.prev_gray: np.ndarray | None = None
        self.flow_hsv  = None   # reused HSV image for visualisation

        # ── ROS ──────────────────────────────────────────────────────────
        self.bridge = CvBridge()

        self.sub = self.create_subscription(
            Image, "/camera/image_raw", self.frame_callback, 10
        )

        self.pub_pre    = self.create_publisher(Image, "/vision/preprocessed",   10)
        self.pub_mask   = self.create_publisher(Image, "/vision/motion_mask",    10)
        self.pub_flow   = self.create_publisher(Image, "/vision/optical_flow",   10)
        self.pub_edge   = self.create_publisher(Image, "/vision/edge_map",       10)
        self.pub_dbg_edge = self.create_publisher(Image, "/vision/debug/edges",  10)
        self.pub_roi    = self.create_publisher(Image, "/vision/roi_candidates", 10)

        self.get_logger().info("Vision preprocessing node ready.")

    # ──────────────────────────────────────────────────────────────────
    def frame_callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        header = msg.header

        msg_time = rclpy.time.Time.from_msg(header.stamp)
        age_ms = (self.get_clock().now().nanoseconds - msg_time.nanoseconds) / 1e6
        if age_ms > 200.0:
            self.get_logger().warn(
                f"Stale frame in preprocess queue ({age_ms:.1f} ms)",
                throttle_duration_sec=2.0,
            )

        # ── Stage 1: Denoise ────────────────────────────────────────────
        if self.filter_type == "bilateral":
            blurred = cv2.bilateralFilter(frame, 7, 60, 60)
        else:
            blurred = cv2.GaussianBlur(frame, (self.blur_k, self.blur_k), 0)

        # ── Stage 2: Contrast enhancement (CLAHE or histogram eq) ───────
        yuv = cv2.cvtColor(blurred, cv2.COLOR_BGR2YUV)
        if self.use_clahe:
            yuv[:, :, 0] = self.clahe.apply(yuv[:, :, 0])
        else:
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        preprocessed = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

        gray = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY)

        # ── Stage 3: Background subtraction + motion mask ───────────────
        motion_viz = np.zeros_like(frame)
        if self.en_motion:
            raw_mask = self.bg_sub.apply(gray, learningRate=self.lr)
            kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask     = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN,  kernel)
            mask     = cv2.morphologyEx(mask,     cv2.MORPH_CLOSE, kernel)
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            self.pub_mask.publish(
                self.bridge.cv2_to_imgmsg(mask_3ch, encoding="bgr8")
            )

            # ── Stage 4: ROI candidates ──────────────────────────────────
            roi_frame = frame.copy()
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) >= self.min_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(roi_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    motion_viz[y:y+h, x:x+w] = frame[y:y+h, x:x+w]

            roi_msg = self.bridge.cv2_to_imgmsg(roi_frame, encoding="bgr8")
            roi_msg.header = header
            self.pub_roi.publish(roi_msg)

        # ── Stage 5: Dense optical flow ──────────────────────────────────
        if self.en_flow and self.prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray,
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            if self.flow_hsv is None or self.flow_hsv.shape[:2] != gray.shape:
                self.flow_hsv = np.zeros((*gray.shape, 3), dtype=np.uint8)
            self.flow_hsv[..., 0] = ang * 180 / np.pi / 2   # hue = direction
            self.flow_hsv[..., 1] = 255
            self.flow_hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            flow_bgr = cv2.cvtColor(self.flow_hsv, cv2.COLOR_HSV2BGR)
            flow_msg = self.bridge.cv2_to_imgmsg(flow_bgr, encoding="bgr8")
            flow_msg.header = header
            self.pub_flow.publish(flow_msg)

        self.prev_gray = gray.copy()

        # ── Stage 6: Canny edges ─────────────────────────────────────────
        if self.en_edge:
            edges   = cv2.Canny(gray, self.c_low, self.c_high)
            edge_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            edge_msg = self.bridge.cv2_to_imgmsg(edge_3ch, encoding="bgr8")
            edge_msg.header = header
            self.pub_edge.publish(edge_msg)
            if self.pub_dbg_edge.get_subscription_count() > 0:
                self.pub_dbg_edge.publish(edge_msg)

        # ── Publish preprocessed ─────────────────────────────────────────
        pre_msg = self.bridge.cv2_to_imgmsg(preprocessed, encoding="bgr8")
        pre_msg.header = header
        self.pub_pre.publish(pre_msg)


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = VisionPreprocessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
