#!/usr/bin/env python3
"""Synchronizes the Gazebo Harmonic digital twin world atomically via Pose_V."""

import json
import math
import time

import gz.transport13 as gzt
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_v_pb2 import Pose_V
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String


class GazeboTwinBridgeNode(Node):
    """Updates Gazebo Harmonic terrain tiles, pooled obstacles/hazards, and ego rig via set_pose_vector."""

    def __init__(self):
        super().__init__('gazebo_twin_bridge_node')

        self.declare_parameter('world_name', 'digital_twin_world')
        self.declare_parameter('update_hz', 10.0)

        self.world_name = str(self.get_parameter('world_name').value)
        rate = max(1.0, float(self.get_parameter('update_hz').value))
        self.gz_service = f'/world/{self.world_name}/set_pose_vector'
        self.gz_node = gzt.Node()

        self.latest_summary = None
        self.latest_decision = {}
        self.latest_roughness = 0.0
        self.updates_sent = 0
        self._prev_counts = {'pothole': 6, 'bump': 6, 'obstacle': 8}

        self.sum_sub = self.create_subscription(String, '/twin/scene_summary', self._sum_cb, 10)
        self.dec_sub = self.create_subscription(String, '/suspension/decision', self._dec_cb, 10)
        self.rough_sub = self.create_subscription(Float32, '/surface/roughness', self._rough_cb, 10)

        self.status_pub = self.create_publisher(String, '/twin/gazebo_sync_status', 10)

        self.timer = self.create_timer(1.0 / rate, self._sync_tick)
        self.get_logger().info(f'GazeboTwinBridgeNode ready (gz service={self.gz_service}).')

    def _sum_cb(self, msg: String):
        try:
            self.latest_summary = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _dec_cb(self, msg: String):
        try:
            self.latest_decision = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _rough_cb(self, msg: Float32):
        self.latest_roughness = float(msg.data)

    @staticmethod
    def _append_pose(batch: Pose_V, name: str, x: float, y: float, z: float, pitch: float = 0.0):
        p = batch.pose.add()
        p.name = name
        p.position.x = float(x)
        p.position.y = float(y)
        p.position.z = float(z)
        p.orientation.y = math.sin(0.5 * pitch)
        p.orientation.w = math.cos(0.5 * pitch)

    def _sync_tick(self):
        if self.latest_summary is None:
            return

        batch = Pose_V()

        # 1. Update 6x4 elevation road tiles
        heights = self.latest_summary.get('tile_heights_6x4', [])
        for i in range(min(24, len(heights))):
            ix = i // 4
            iy = i % 4
            tx = 2.0 + ix * 2.0
            ty = -2.25 + iy * 1.5
            tz = -0.03 + float(heights[i])
            self._append_pose(batch, f'terrain_tile_{i}', tx, ty, tz)

        # 2. Update pooled potholes (6), bumps (6), obstacles (8)
        potholes = self.latest_summary.get('potholes', [])
        n_ph = min(6, len(potholes))
        for idx in range(max(n_ph, self._prev_counts['pothole'])):
            if idx < n_ph:
                p = potholes[idx]
                self._append_pose(batch, f'pothole_pool_{idx}', p['x_m'], p['y_m'], -0.025)
            else:
                self._append_pose(batch, f'pothole_pool_{idx}', 0.0, 0.0, -20.0)
        self._prev_counts['pothole'] = n_ph

        bumps = self.latest_summary.get('bumps', [])
        n_bp = min(6, len(bumps))
        for idx in range(max(n_bp, self._prev_counts['bump'])):
            if idx < n_bp:
                b = bumps[idx]
                self._append_pose(batch, f'bump_pool_{idx}', b['x_m'], b['y_m'], max(0.03, b['z_m']))
            else:
                self._append_pose(batch, f'bump_pool_{idx}', 0.0, 0.0, -20.0)
        self._prev_counts['bump'] = n_bp

        obstacles = self.latest_summary.get('obstacles', [])
        n_ob = min(8, len(obstacles))
        for idx in range(max(n_ob, self._prev_counts['obstacle'])):
            if idx < n_ob:
                o = obstacles[idx]
                self._append_pose(batch, f'obstacle_pool_{idx}', o['x_m'], o['y_m'], max(0.35, 0.5 * o['sz']))
            else:
                self._append_pose(batch, f'obstacle_pool_{idx}', 0.0, 0.0, -20.0)
        self._prev_counts['obstacle'] = n_ob

        # 3. Animate ego vehicle heave/pitch from active suspension state
        state = self.latest_decision.get('state', 'CRUISE')
        heave = 0.28
        pitch = 0.0
        if state == 'PRE_LOAD':
            heave += 0.02
            pitch = -0.02
        elif state == 'IMPACT_ABSORB':
            heave -= 0.04 * max(0.3, self.latest_roughness)
            pitch = 0.035 * max(0.3, self.latest_roughness)
        self._append_pose(batch, 'ego_vehicle', 0.0, 0.0, heave, pitch=pitch)

        ok, rep = self.gz_node.request(self.gz_service, batch, Pose_V, Boolean, 250)
        synced = bool(ok and rep is not None and getattr(rep, 'data', False))
        if synced:
            self.updates_sent += 1

        self.status_pub.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'synced': synced,
            'updates_sent': self.updates_sent,
            'potholes_synced': n_ph,
            'bumps_synced': n_bp,
            'obstacles_synced': n_ob,
            'ego_state': state,
        })))


def main(args=None):
    rclpy.init(args=args)
    node = GazeboTwinBridgeNode()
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
