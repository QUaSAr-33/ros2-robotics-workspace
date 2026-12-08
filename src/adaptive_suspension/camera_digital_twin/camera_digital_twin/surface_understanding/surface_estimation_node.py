import json
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float32, Float32MultiArray, String
from custom_interfaces.msg import GlobalMotion


class SurfaceEstimationNode(Node):
    """Fuses tracked hazards, continuum terrain physics, and ego-motion into surface state."""

    def __init__(self):
        super().__init__('surface_estimation_node')

        self.declare_parameter('image_height', 480.0)
        self.declare_parameter('lookahead_range_m', 4.0)
        self.img_h = float(self.get_parameter('image_height').value)
        self.lookahead_m = float(self.get_parameter('lookahead_range_m').value)

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.tracks_sub = self.create_subscription(
            String, '/temporal/tracked_hazards', self.tracks_callback, 10
        )
        self.twin_sub = self.create_subscription(
            String, '/twin/scene_summary', self.twin_callback, 10
        )
        self.physics_sub = self.create_subscription(
            Float32MultiArray, '/geometry/terrain_physics', self.physics_callback, 10
        )
        self.motion_sub = self.create_subscription(
            GlobalMotion, '/motion/global', self.motion_callback, qos_sensor
        )

        self.est_pub = self.create_publisher(String, '/surface/estimation', 10)
        self.roughness_pub = self.create_publisher(Float32, '/surface/roughness', 10)

        self.mean_vm_stress = 0.0
        self.max_terrain_accel = 0.0
        self.ego_confidence = 1.0
        self.ego_shake = 0.0
        self.latest_tracks = []
        self.latest_twin = {}

        self.timer = self.create_timer(0.1, self.publish_estimation)
        self.get_logger().info('Surface Estimation Node online.')

    def physics_callback(self, msg: Float32MultiArray):
        if len(msg.data) >= 2:
            self.mean_vm_stress = float(msg.data[0])
            self.max_terrain_accel = float(msg.data[1])

    def motion_callback(self, msg: GlobalMotion):
        self.ego_confidence = float(msg.confidence)
        self.ego_shake = float(np.hypot(msg.tx, msg.ty) + abs(msg.theta) * 50.0)

    def tracks_callback(self, msg: String):
        try:
            payload = json.loads(msg.data)
            self.latest_tracks = payload.get('tracks', [])
        except json.JSONDecodeError:
            return

    def twin_callback(self, msg: String):
        try:
            self.latest_twin = json.loads(msg.data)
        except json.JSONDecodeError:
            return

    def publish_estimation(self):
        stress_term = min(1.0, self.mean_vm_stress / 250.0)
        shake_term = min(1.0, self.ego_shake / 25.0)
        hazard_term = min(1.0, sum(t.get('severity', 0.0) for t in self.latest_tracks) * 0.5)
        twin_rel = abs(float(self.latest_twin.get('min_corridor_z_m', 0.0))) + max(
            0.0, float(self.latest_twin.get('max_corridor_z_m', 0.0))
        )
        twin_term = min(1.0, twin_rel / 0.18)
        roughness = float(np.clip(
            0.35 * stress_term + 0.15 * shake_term + 0.25 * hazard_term + 0.25 * twin_term,
            0.0, 1.0,
        ))

        dominant = None
        if self.latest_tracks:
            dominant = max(self.latest_tracks, key=lambda t: t.get('severity', 0.0) / max(0.2, t.get('tti_s', 9.9)))
            cy = float(dominant.get('cy', self.img_h * 0.5))
            dist_m = max(0.2, ((self.img_h - cy) / self.img_h) * self.lookahead_m)
            dominant = {
                'track_id': dominant['track_id'],
                'severity': dominant['severity'],
                'tti_s': dominant['tti_s'],
                'distance_m': round(dist_m, 2),
            }
        elif self.latest_twin.get('potholes') or self.latest_twin.get('bumps'):
            # Fallback dominant hazard directly from full-frame 3D twin corridor
            cand = (self.latest_twin.get('potholes') or []) + (self.latest_twin.get('bumps') or [])
            nearest = min(cand, key=lambda c: c.get('x_m', 99.0))
            dist_m = max(0.2, float(nearest.get('x_m', 5.0)))
            dominant = {
                'track_id': 9000,
                'severity': round(min(1.0, max(0.25, abs(float(nearest.get('z_m', 0.05))) * 6.0)), 3),
                'tti_s': round(dist_m / 4.0, 3),
                'distance_m': round(dist_m, 2),
            }

        if dominant and dominant['severity'] >= 0.45:
            surface_class = 'HAZARD_POTHOLE'
        elif roughness >= 0.55:
            surface_class = 'ROUGH'
        elif roughness >= 0.25:
            surface_class = 'MINOR_DISTURBANCE'
        else:
            surface_class = 'SMOOTH'

        out = {
            'timestamp': time.time(),
            'surface_class': surface_class,
            'roughness_index': round(roughness, 4),
            'mean_von_mises': round(self.mean_vm_stress, 3),
            'max_terrain_accel': round(self.max_terrain_accel, 3),
            'ego_confidence': round(self.ego_confidence, 3),
            'active_hazards': len(self.latest_tracks),
            'twin_points': int(self.latest_twin.get('points_projected', 0)),
            'twin_obstacles': len(self.latest_twin.get('obstacles', [])),
            'dominant_hazard': dominant,
        }
        self.est_pub.publish(String(data=json.dumps(out)))
        self.roughness_pub.publish(Float32(data=roughness))


def main(args=None):
    rclpy.init(args=args)
    node = SurfaceEstimationNode()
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
