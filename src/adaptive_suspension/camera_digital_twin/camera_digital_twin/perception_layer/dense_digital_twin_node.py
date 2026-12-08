#!/usr/bin/env python3
"""Full-frame dense optical-flow, depth/elevation estimation, segmentation & 3D digital twin node."""

import json
import math
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from custom_interfaces.msg import GlobalMotion


# Semantic class IDs
CLS_GROUND = 0
CLS_POTHOLE = 1
CLS_BUMP = 2
CLS_OBSTACLE = 3
CLS_SKY = 4

CLASS_COLORS_BGR = {
    CLS_GROUND: (90, 95, 90),
    CLS_POTHOLE: (255, 110, 20),   # Blue-cyan in BGR
    CLS_BUMP: (0, 210, 255),       # Amber-yellow in BGR
    CLS_OBSTACLE: (40, 40, 245),   # Red in BGR
    CLS_SKY: (55, 45, 40),
}


class DenseDigitalTwinNode(Node):
    """Projects every pixel of the camera feed into a synchronized 3D ROS digital twin."""

    def __init__(self):
        super().__init__('dense_digital_twin_node')

        self.declare_parameter('camera_height_m', 0.55)
        self.declare_parameter('camera_tilt_rad', 0.22)
        self.declare_parameter('max_range_m', 18.0)
        self.declare_parameter('pixel_stride', 1)          # 1 = project EVERY pixel
        self.declare_parameter('mesh_cols', 64)
        self.declare_parameter('mesh_rows', 48)
        self.declare_parameter('depth_backend', 'hybrid_flow')
        self.declare_parameter('process_rate_hz', 12.0)

        self.cam_h = float(self.get_parameter('camera_height_m').value)
        self.cam_tilt = float(self.get_parameter('camera_tilt_rad').value)
        self.max_range = float(self.get_parameter('max_range_m').value)
        self.pixel_stride = max(1, int(self.get_parameter('pixel_stride').value))
        self.mesh_cols = max(8, int(self.get_parameter('mesh_cols').value))
        self.mesh_rows = max(8, int(self.get_parameter('mesh_rows').value))
        self.depth_backend = str(self.get_parameter('depth_backend').value)
        self.min_period = 1.0 / max(1.0, float(self.get_parameter('process_rate_hz').value))

        self.bridge = CvBridge()
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis.setFinestScale(2)

        self.intrinsics = None
        self.ray_cache = None
        self.prev_gray = None
        self.prev_depth = None
        self.last_proc_ts = 0.0
        self.ego_x = 0.0
        self.ego_y = 0.0
        self.ego_yaw = 0.0
        self.last_motion_ts = time.monotonic()

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )

        self.info_sub = self.create_subscription(
            CameraInfo, '/camera/rectified/camera_info', self._info_cb, qos_sensor
        )
        self.raw_info_sub = self.create_subscription(
            CameraInfo, '/camera/camera_info', self._info_cb, qos_sensor
        )
        self.img_sub = self.create_subscription(
            Image, '/camera/rectified', self._img_cb, qos_sensor
        )
        self.motion_sub = self.create_subscription(
            GlobalMotion, '/motion/global', self._motion_cb, qos_sensor
        )

        # Full-frame 3D digital twin publishers
        self.pc_pub = self.create_publisher(PointCloud2, '/twin/pointcloud', qos_sensor)
        self.sem_pc_pub = self.create_publisher(PointCloud2, '/twin/semantic_pointcloud', qos_sensor)
        self.mesh_pub = self.create_publisher(Marker, '/twin/surface_mesh', 10)
        self.markers_pub = self.create_publisher(MarkerArray, '/twin/object_markers', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/twin/occupancy_grid', 10)
        self.depth_pub = self.create_publisher(Image, '/twin/depth_map', qos_sensor)
        self.elev_pub = self.create_publisher(Image, '/twin/elevation_map', qos_sensor)
        self.seg_pub = self.create_publisher(Image, '/twin/segmentation', qos_sensor)
        self.flow_vis_pub = self.create_publisher(Image, '/twin/dense_flow_vis', qos_sensor)
        self.summary_pub = self.create_publisher(String, '/twin/scene_summary', 10)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static_camera_tf()

        self.pc_fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        self.pc_dtype = np.dtype([
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('rgb', np.uint32),
        ])

        self.get_logger().info(
            f'DenseDigitalTwinNode online (stride={self.pixel_stride}, backend={self.depth_backend}).'
        )

    def _publish_static_camera_tf(self):
        tf_msg = TransformStamped()
        tf_msg.header.stamp = self.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'base_link'
        tf_msg.child_frame_id = 'camera_frame'
        tf_msg.transform.translation.x = 0.0
        tf_msg.transform.translation.y = 0.0
        tf_msg.transform.translation.z = self.cam_h
        # Pitch downward around +Y by cam_tilt
        half = 0.5 * self.cam_tilt
        tf_msg.transform.rotation.y = math.sin(half)
        tf_msg.transform.rotation.w = math.cos(half)
        self.static_tf.sendTransform(tf_msg)

    def _info_cb(self, msg: CameraInfo):
        if self.intrinsics is not None:
            return
        fx = msg.k[0] if msg.k[0] > 1.0 else 620.0
        fy = msg.k[4] if msg.k[4] > 1.0 else 620.0
        cx = msg.k[2] if msg.k[2] > 1.0 else msg.width * 0.5
        cy = msg.k[5] if msg.k[5] > 1.0 else msg.height * 0.5
        self.intrinsics = (int(msg.width), int(msg.height), float(fx), float(fy), float(cx), float(cy))

    def _motion_cb(self, msg: GlobalMotion):
        now = time.monotonic()
        dt = max(0.005, min(now - self.last_motion_ts, 0.2))
        self.last_motion_ts = now
        # Advance ego odometry smoothly from optical ego-motion proxy
        fwd = max(0.0, float(-msg.ty) * 0.03)
        self.ego_yaw += float(msg.theta) * 0.05
        self.ego_x += fwd * math.cos(self.ego_yaw)
        self.ego_y += fwd * math.sin(self.ego_yaw)

        odom_tf = TransformStamped()
        odom_tf.header.stamp = self.get_clock().now().to_msg()
        odom_tf.header.frame_id = 'odom'
        odom_tf.child_frame_id = 'base_link'
        odom_tf.transform.translation.x = self.ego_x % 50.0
        odom_tf.transform.translation.y = self.ego_y
        odom_tf.transform.translation.z = 0.0
        odom_tf.transform.rotation.z = math.sin(0.5 * self.ego_yaw)
        odom_tf.transform.rotation.w = math.cos(0.5 * self.ego_yaw)
        self.tf_broadcaster.sendTransform(odom_tf)

    def _ensure_rays(self, w: int, h: int):
        if self.ray_cache is not None and self.ray_cache['shape'] == (h, w):
            return self.ray_cache

        if self.intrinsics is not None:
            _, _, fx, fy, cx, cy = self.intrinsics
        else:
            fx = fy = 620.0
            cx, cy = w * 0.5, h * 0.5

        uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x_c = (uu - cx) / fx
        y_c = (vv - cy) / fy

        ct = math.cos(self.cam_tilt)
        st = math.sin(self.cam_tilt)
        dir_x = ct - y_c * st
        dir_y = -x_c
        dir_z = -st - y_c * ct
        norm = np.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z) + 1e-6
        ux, uy, uz = dir_x / norm, dir_y / norm, dir_z / norm

        ground_ray_mask = dir_z < -0.025
        denom = np.where(ground_ray_mask, -dir_z, 0.025)
        t_plane = np.clip(self.cam_h / denom, 0.45, self.max_range).astype(np.float32)

        # Normalized screen basis for background polynomial flow fit
        un = (uu / max(1.0, w - 1)) * 2.0 - 1.0
        vn = (vv / max(1.0, h - 1)) * 2.0 - 1.0
        roi_y0 = int(h * 0.52)

        self.ray_cache = {
            'shape': (h, w),
            'uu': uu,
            'vv': vv,
            'un': un,
            'vn': vn,
            'dir_x': dir_x,
            'dir_y': dir_y,
            'dir_z': dir_z,
            'ux': ux,
            'uy': uy,
            'uz': uz,
            'ground_ray_mask': ground_ray_mask,
            't_plane': t_plane,
            'roi_y0': roi_y0,
            'horizon_y': int(max(10, min(h - 20, cy - fy * math.tan(self.cam_tilt)))),
        }
        return self.ray_cache

    def _fit_background_flow(self, flow: np.ndarray, rc: dict):
        h, w = rc['shape']
        y0 = rc['roi_y0']
        stride = 8
        un_s = rc['un'][y0::stride, ::stride].ravel()
        vn_s = rc['vn'][y0::stride, ::stride].ravel()
        fx_s = flow[y0::stride, ::stride, 0].ravel()
        fy_s = flow[y0::stride, ::stride, 1].ravel()

        A = np.column_stack([np.ones_like(un_s), un_s, vn_s, un_s * vn_s, vn_s * vn_s])
        # Two-pass trimmed least squares to reject anomalous bumps/obstacles
        cx, *_ = np.linalg.lstsq(A, fx_s, rcond=None)
        cy, *_ = np.linalg.lstsq(A, fy_s, rcond=None)
        res = np.hypot(fx_s - A @ cx, fy_s - A @ cy)
        thr = max(1.2, float(np.percentile(res, 72)))
        inl = res <= thr
        if np.sum(inl) >= 20:
            cx, *_ = np.linalg.lstsq(A[inl], fx_s[inl], rcond=None)
            cy, *_ = np.linalg.lstsq(A[inl], fy_s[inl], rcond=None)

        un, vn = rc['un'], rc['vn']
        uv = un * vn
        v2 = vn * vn
        fx_bg = cx[0] + cx[1] * un + cx[2] * vn + cx[3] * uv + cx[4] * v2
        fy_bg = cy[0] + cy[1] * un + cy[2] * vn + cy[3] * uv + cy[4] * v2
        return fx_bg.astype(np.float32), fy_bg.astype(np.float32)

    def _img_cb(self, msg: Image):
        now = time.monotonic()
        if now - self.last_proc_ts < self.min_period:
            return
        self.last_proc_ts = now

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return

        h, w = bgr.shape[:2]
        rc = self._ensure_rays(w, h)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray.copy()
            return

        # 1. Full-frame dense optical flow
        flow = self.dis.calc(self.prev_gray, gray, None)
        self.prev_gray = gray.copy()

        # Publish HSV optical flow visualization
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv_vis = np.zeros((h, w, 3), dtype=np.uint8)
        hsv_vis[..., 0] = (ang * 90.0 / np.pi).astype(np.uint8)
        hsv_vis[..., 1] = 220
        hsv_vis[..., 2] = np.clip(mag * 18.0, 0, 255).astype(np.uint8)
        flow_bgr = cv2.cvtColor(hsv_vis, cv2.COLOR_HSV2BGR)
        flow_msg = self.bridge.cv2_to_imgmsg(flow_bgr, encoding='bgr8')
        flow_msg.header = msg.header
        self.flow_vis_pub.publish(flow_msg)

        # 2. Dense parallax & local photometric relief -> elevation + segmentation
        fx_bg, fy_bg = self._fit_background_flow(flow, rc)
        res_mag = np.hypot(flow[..., 0] - fx_bg, flow[..., 1] - fy_bg)
        flow_smooth = cv2.GaussianBlur(res_mag, (7, 7), 0)

        gray_f = gray.astype(np.float32)
        local_bg = cv2.GaussianBlur(gray_f, (45, 45), 0)
        rel_lum = gray_f - local_bg
        grad_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.GaussianBlur(np.hypot(grad_x, grad_y), (7, 7), 0)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[..., 1].astype(np.float32)
        hsv_v = hsv[..., 2].astype(np.float32)

        t_plane = rc['t_plane']
        ground_ray = rc['ground_ray_mask']

        # Foreground vertical obstacles (above horizon or standing out with strong flow/chroma/edge)
        above_horizon = ~ground_ray
        sky_like = above_horizon & (grad_mag < 16.0) & (sat < 85.0) & (mag < 2.2)
        vert_parallax = np.clip((mag - 1.2) * 0.45 + (flow_smooth - 1.5) * 0.35, 0.0, 5.0)
        vert_cue = (
            above_horizon & (~sky_like) & ((mag >= 1.5) | (sat >= 90.0) | (grad_mag >= 22.0))
        ) | (ground_ray & (flow_smooth > 2.4) & (sat > 95.0))

        # Depth estimation per pixel
        t_est = t_plane.copy()
        # Closer range for vertical obstacles detected via parallax / structure
        hor_dist_proxy = np.clip(self.cam_h / np.maximum(0.03, np.abs(rc['dir_z'])), 1.5, self.max_range)
        t_vert = np.clip(hor_dist_proxy / (1.0 + 0.35 * vert_parallax + 0.008 * sat), 1.2, self.max_range)
        t_est = np.where(vert_cue, np.minimum(t_plane, t_vert), t_est)
        t_est = np.where(sky_like, self.max_range, t_est)

        if self.prev_depth is not None and self.prev_depth.shape == t_est.shape:
            t_est = 0.65 * t_est + 0.35 * self.prev_depth
        self.prev_depth = t_est.copy()

        # Project all pixels into base_link: camera at (0, 0, cam_h)
        X = (t_est * rc['dir_x']).astype(np.float32)
        Y = (t_est * rc['dir_y']).astype(np.float32)
        Z = (self.cam_h + t_est * rc['dir_z']).astype(np.float32)

        # Ground road relief inside drivable ground rays (pothole depressions & speed bumps)
        road_zone = ground_ray & (~vert_cue) & (np.abs(Y) < 4.5) & (X < 14.0)
        pothole_mask = road_zone & (rel_lum < -24.0) & (hsv_v < 70.0)
        bump_mask = road_zone & (~pothole_mask) & ((rel_lum > 34.0) | ((grad_y < -25.0) & (flow_smooth > 1.2)))
        # Suppress thin lane dashes inside bump mask by requiring wider connected height or yellow/earth ridge
        lane_white_dash = (np.abs(Y) < 0.28) & (sat < 35.0) & (hsv_v > 195.0)
        bump_mask = bump_mask & (~lane_white_dash)

        # Apply smooth physical elevation relief to Z (and keep obstacles > 0.22 m)
        elev_rel = np.zeros_like(Z)
        elev_rel = np.where(pothole_mask, -np.clip((-rel_lum - 18.0) / 380.0, 0.04, 0.14), elev_rel)
        elev_rel = np.where(bump_mask, np.clip((rel_lum - 20.0) / 420.0, 0.04, 0.22), elev_rel)
        elev_rel = cv2.GaussianBlur(elev_rel, (7, 7), 0)

        # Preserve true raised Z on vertical obstacle blobs
        Z = np.where(vert_cue & (Z < 0.22), 0.28 + 0.04 * vert_parallax, Z)
        Z = np.where(ground_ray & (~vert_cue), elev_rel, Z)
        Z = np.clip(Z, -0.30, 3.0).astype(np.float32)

        # Per-pixel segmentation classes
        seg = np.full((h, w), CLS_GROUND, dtype=np.uint8)
        seg[sky_like] = CLS_SKY
        seg[Z < -0.032] = CLS_POTHOLE
        seg[(Z > 0.035) & (Z <= 0.22)] = CLS_BUMP
        seg[vert_cue | (Z > 0.22)] = CLS_OBSTACLE

        # 3. Publish depth, elevation & segmentation images
        depth_msg = self.bridge.cv2_to_imgmsg(t_est.astype(np.float32), encoding='32FC1')
        depth_msg.header = msg.header
        depth_msg.header.frame_id = 'base_link'
        self.depth_pub.publish(depth_msg)

        elev_msg = self.bridge.cv2_to_imgmsg(Z, encoding='32FC1')
        elev_msg.header = depth_msg.header
        self.elev_pub.publish(elev_msg)

        seg_bgr = np.zeros_like(bgr)
        for cls_id, col in CLASS_COLORS_BGR.items():
            seg_bgr[seg == cls_id] = col
        seg_overlay = cv2.addWeighted(bgr, 0.48, seg_bgr, 0.52, 0.0)
        seg_msg = self.bridge.cv2_to_imgmsg(seg_overlay, encoding='bgr8')
        seg_msg.header = depth_msg.header
        self.seg_pub.publish(seg_msg)

        # 4. Project EVERY valid non-sky pixel into PointCloud2 (RGB + semantic)
        self._publish_pointclouds(depth_msg.header, X, Y, Z, bgr, seg_bgr, seg)

        # 5. Surface mesh TRIANGLE_LIST (64x48 continuous grid)
        self._publish_surface_mesh(depth_msg.header, X, Y, Z, bgr, seg)

        # 6. Cluster obstacles/potholes/bumps -> MarkerArray + OccupancyGrid + JSON scene summary
        self._publish_clusters_grid_summary(depth_msg.header, X, Y, Z, seg)

    def _publish_pointclouds(self, header, X, Y, Z, bgr, seg_bgr, seg):
        s = self.pixel_stride
        Xs = X[::s, ::s]
        Ys = Y[::s, ::s]
        Zs = Z[::s, ::s]
        valid = (seg[::s, ::s] != CLS_SKY) & (Xs >= 0.4) & (Xs <= self.max_range - 0.3)

        pts_x = Xs[valid]
        pts_y = Ys[valid]
        pts_z = Zs[valid]
        n_pts = int(pts_x.size)
        if n_pts == 0:
            return

        bgr_v = bgr[::s, ::s][valid]
        rgb_u32 = (
            (bgr_v[:, 2].astype(np.uint32) << 16)
            | (bgr_v[:, 1].astype(np.uint32) << 8)
            | bgr_v[:, 0].astype(np.uint32)
        )
        arr = np.empty(n_pts, dtype=self.pc_dtype)
        arr['x'] = pts_x
        arr['y'] = pts_y
        arr['z'] = pts_z
        arr['rgb'] = rgb_u32

        pc_msg = PointCloud2()
        pc_msg.header = header
        pc_msg.height = 1
        pc_msg.width = n_pts
        pc_msg.fields = self.pc_fields
        pc_msg.is_bigendian = False
        pc_msg.point_step = 16
        pc_msg.row_step = 16 * n_pts
        pc_msg.is_dense = True
        pc_msg.data = arr.tobytes()
        self.pc_pub.publish(pc_msg)

        sem_v = seg_bgr[::s, ::s][valid]
        sem_u32 = (
            (sem_v[:, 2].astype(np.uint32) << 16)
            | (sem_v[:, 1].astype(np.uint32) << 8)
            | sem_v[:, 0].astype(np.uint32)
        )
        arr['rgb'] = sem_u32
        sem_msg = PointCloud2()
        sem_msg.header = header
        sem_msg.height = 1
        sem_msg.width = n_pts
        sem_msg.fields = self.pc_fields
        sem_msg.is_bigendian = False
        sem_msg.point_step = 16
        sem_msg.row_step = 16 * n_pts
        sem_msg.is_dense = True
        sem_msg.data = arr.tobytes()
        self.sem_pc_pub.publish(sem_msg)

    def _publish_surface_mesh(self, header, X, Y, Z, bgr, seg):
        rows, cols = self.mesh_rows, self.mesh_cols
        X_g = cv2.resize(X, (cols, rows), interpolation=cv2.INTER_AREA)
        Y_g = cv2.resize(Y, (cols, rows), interpolation=cv2.INTER_AREA)
        Z_g = cv2.resize(Z, (cols, rows), interpolation=cv2.INTER_AREA)
        rgb_g = cv2.resize(bgr, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sky_g = cv2.resize((seg == CLS_SKY).astype(np.uint8), (cols, rows), interpolation=cv2.INTER_NEAREST) > 0

        marker = Marker()
        marker.header = header
        marker.ns = 'terrain_mesh'
        marker.id = 0
        marker.type = Marker.TRIANGLE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 1.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0

        pts_list = []
        cols_list = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                if sky_g[r, c] or sky_g[r + 1, c] or sky_g[r, c + 1] or sky_g[r + 1, c + 1]:
                    continue
                if max(X_g[r, c], X_g[r + 1, c], X_g[r, c + 1], X_g[r + 1, c + 1]) > self.max_range - 0.5:
                    continue
                # Jump guard so foreground obstacles don't stretch triangles into horizon
                z_patch = (Z_g[r, c], Z_g[r + 1, c], Z_g[r, c + 1], Z_g[r + 1, c + 1])
                x_patch = (X_g[r, c], X_g[r + 1, c], X_g[r, c + 1], X_g[r + 1, c + 1])
                if max(x_patch) - min(x_patch) > 4.5 or max(z_patch) - min(z_patch) > 1.2:
                    continue

                tris = [
                    ((r, c), (r + 1, c), (r, c + 1)),
                    ((r + 1, c), (r + 1, c + 1), (r, c + 1)),
                ]
                for a, b, d in tris:
                    for rr, cc in (a, b, d):
                        pts_list.append(Point(
                            x=float(X_g[rr, cc]),
                            y=float(Y_g[rr, cc]),
                            z=float(Z_g[rr, cc]),
                        ))
                        b_c, g_c, r_c = rgb_g[rr, cc]
                        cols_list.append(ColorRGBA(r=float(r_c), g=float(g_c), b=float(b_c), a=0.92))

        marker.points = pts_list
        marker.colors = cols_list
        self.mesh_pub.publish(marker)

    def _extract_class_boxes(self, X, Y, Z, mask: np.ndarray, cls_name: str, min_area: int, max_items: int):
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        items = []
        for lbl in range(1, num):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp = labels == lbl
            xs = X[comp]
            ys = Y[comp]
            zs = Z[comp]
            valid = (xs >= 0.6) & (xs <= 15.0) & (np.abs(ys) <= 5.5)
            if int(np.sum(valid)) < min_area:
                continue
            xv, yv, zv = xs[valid], ys[valid], zs[valid]
            items.append({
                'class': cls_name,
                'x_m': round(float(np.mean(xv)), 3),
                'y_m': round(float(np.mean(yv)), 3),
                'z_m': round(float(np.mean(zv)), 3),
                'sx': round(float(max(0.25, np.percentile(xv, 95) - np.percentile(xv, 5))), 3),
                'sy': round(float(max(0.25, np.percentile(yv, 95) - np.percentile(yv, 5))), 3),
                'sz': round(float(max(0.08, np.max(zv) - min(0.0, float(np.min(zv))))), 3),
                'area_px': area,
            })
        items.sort(key=lambda d: d['x_m'])
        return items[:max_items]

    def _publish_clusters_grid_summary(self, header, X, Y, Z, seg):
        potholes = self._extract_class_boxes(X, Y, Z, seg == CLS_POTHOLE, 'pothole', min_area=90, max_items=6)
        bumps = self._extract_class_boxes(X, Y, Z, seg == CLS_BUMP, 'bump', min_area=120, max_items=6)
        obstacles = self._extract_class_boxes(X, Y, Z, seg == CLS_OBSTACLE, 'obstacle', min_area=140, max_items=8)

        # Build MarkerArray for RViz2
        m_arr = MarkerArray()
        clear_m = Marker()
        clear_m.header = header
        clear_m.action = Marker.DELETEALL
        m_arr.markers.append(clear_m)

        mid = 1
        palette = {
            'pothole': ColorRGBA(r=0.1, g=0.6, b=1.0, a=0.75),
            'bump': ColorRGBA(r=1.0, g=0.75, b=0.1, a=0.75),
            'obstacle': ColorRGBA(r=1.0, g=0.15, b=0.15, a=0.78),
        }
        for group in (potholes, bumps, obstacles):
            for obj in group:
                m = Marker()
                m.header = header
                m.ns = obj['class']
                m.id = mid
                mid += 1
                m.type = Marker.CUBE
                m.action = Marker.ADD
                m.pose.position.x = obj['x_m']
                m.pose.position.y = obj['y_m']
                m.pose.position.z = obj['z_m'] if obj['class'] != 'obstacle' else 0.5 * obj['sz']
                m.pose.orientation.w = 1.0
                m.scale.x = obj['sx']
                m.scale.y = obj['sy']
                m.scale.z = obj['sz']
                m.color = palette[obj['class']]
                m_arr.markers.append(m)
        self.markers_pub.publish(m_arr)

        # Build local metric OccupancyGrid (0..16m forward x -6..+6m wide at 0.2m res)
        res = 0.2
        gw, gh = 80, 60  # X=80 cells (16m), Y=60 cells (12m centered at 0)
        grid_vals = np.full((gh, gw), -1, dtype=np.int8)
        gx = np.floor(X / res).astype(np.int32)
        gy = np.floor((Y + 6.0) / res).astype(np.int32)
        in_g = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh) & (seg != CLS_SKY)
        gx_v, gy_v, seg_v = gx[in_g], gy[in_g], seg[in_g]
        grid_vals[gy_v[seg_v == CLS_GROUND], gx_v[seg_v == CLS_GROUND]] = 0
        grid_vals[gy_v[seg_v == CLS_BUMP], gx_v[seg_v == CLS_BUMP]] = 55
        grid_vals[gy_v[seg_v == CLS_POTHOLE], gx_v[seg_v == CLS_POTHOLE]] = 85
        grid_vals[gy_v[seg_v == CLS_OBSTACLE], gx_v[seg_v == CLS_OBSTACLE]] = 100

        og = OccupancyGrid()
        og.header = header
        og.info.resolution = res
        og.info.width = gw
        og.info.height = gh
        og.info.origin.position.x = 0.0
        og.info.origin.position.y = -6.0
        og.info.origin.orientation.w = 1.0
        og.data = grid_vals.ravel().tolist()
        self.grid_pub.publish(og)

        # Sample 6 (x: 1..13m) x 4 (y: -3..+3m) elevation grid for Gazebo dynamic roadbed
        tile_heights = []
        valid_ground = (seg != CLS_SKY) & (seg != CLS_OBSTACLE)
        for ix in range(6):
            x0, x1 = 1.0 + ix * 2.0, 3.0 + ix * 2.0
            for iy in range(4):
                y0, y1 = -3.0 + iy * 1.5, -1.5 + iy * 1.5
                sel = valid_ground & (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
                h_val = float(np.mean(Z[sel])) if np.any(sel) else 0.0
                tile_heights.append(round(max(-0.18, min(0.30, h_val)), 4))

        corridor = valid_ground & (X >= 0.8) & (X <= 6.0) & (np.abs(Y) <= 1.2)
        min_z = float(np.min(Z[corridor])) if np.any(corridor) else 0.0
        max_z = float(np.max(Z[corridor])) if np.any(corridor) else 0.0

        summary = {
            'timestamp': time.time(),
            'points_projected': int(np.sum((seg != CLS_SKY) & (X >= 0.4) & (X <= self.max_range - 0.3))),
            'min_corridor_z_m': round(min_z, 4),
            'max_corridor_z_m': round(max_z, 4),
            'potholes': potholes,
            'bumps': bumps,
            'obstacles': obstacles,
            'tile_heights_6x4': tile_heights,
        }
        self.summary_pub.publish(String(data=json.dumps(summary)))


def main(args=None):
    rclpy.init(args=args)
    node = DenseDigitalTwinNode()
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
