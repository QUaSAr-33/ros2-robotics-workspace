import json
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from scipy.spatial import cKDTree
from std_msgs.msg import Float32MultiArray, String
from custom_interfaces.msg import FeatureMotionArray


class ClusteringAndRegionFormationNode(Node):
    """Clusters continuum residual features into spatial hazard regions."""

    def __init__(self):
        super().__init__('clustering_and_region_formation_node')

        self.declare_parameter('cluster_radius_px', 65.0)
        self.declare_parameter('min_cluster_points', 3)
        self.declare_parameter('stress_percentile', 55.0)
        self.declare_parameter('min_stress_threshold', 0.05)

        self.cluster_radius = float(self.get_parameter('cluster_radius_px').value)
        self.min_cluster_pts = int(self.get_parameter('min_cluster_points').value)
        self.stress_pct = float(self.get_parameter('stress_percentile').value)
        self.min_stress = float(self.get_parameter('min_stress_threshold').value)

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.residual_sub = self.create_subscription(
            FeatureMotionArray, '/geometry/residual_field', self.residual_callback, qos_sensor
        )
        self.ground_sub = self.create_subscription(
            FeatureMotionArray, '/geometry/ground_residuals', self.ground_callback, qos_sensor
        )

        self.clusters_pub = self.create_publisher(String, '/temporal/clusters', 10)
        self.metrics_pub = self.create_publisher(Float32MultiArray, '/temporal/cluster_metrics', 10)

        self._latest_ground_stress = None
        self.get_logger().info('Clustering & Region Formation Node online.')

    def ground_callback(self, msg: FeatureMotionArray):
        if msg.features:
            self._latest_ground_stress = np.array(
                [[f.x, f.y, f.magnitude] for f in msg.features], dtype=np.float32
            )

    def _connected_components(self, pts: np.ndarray) -> list:
        n = len(pts)
        if n == 0:
            return []
        tree = cKDTree(pts)
        visited = np.zeros(n, dtype=bool)
        components = []
        for idx in range(n):
            if visited[idx]:
                continue
            stack = [idx]
            visited[idx] = True
            comp = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nbr in tree.query_ball_point(pts[cur], self.cluster_radius):
                    if not visited[nbr]:
                        visited[nbr] = True
                        stack.append(nbr)
            components.append(comp)
        return components

    def residual_callback(self, msg: FeatureMotionArray):
        if len(msg.features) < self.min_cluster_pts:
            self._publish_regions([], msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            return

        pts = np.array([[f.x, f.y] for f in msg.features], dtype=np.float32)
        stress = np.array([max(0.0, float(f.magnitude)) for f in msg.features], dtype=np.float32)
        disp = np.array([np.hypot(f.dx, f.dy) for f in msg.features], dtype=np.float32)
        entity_ids = np.array([int(round(f.confidence)) for f in msg.features], dtype=np.int32)

        score = stress + 10.0 * disp
        if np.max(score) <= 1e-6 and self._latest_ground_stress is not None and len(self._latest_ground_stress) > 0:
            gtree = cKDTree(self._latest_ground_stress[:, :2])
            _, nearest = gtree.query(pts)
            score = np.maximum(score, self._latest_ground_stress[nearest, 2])

        thresh = max(self.min_stress, float(np.percentile(score, self.stress_pct)))
        active_idx = np.where(score >= thresh)[0]
        if len(active_idx) < self.min_cluster_pts:
            active_idx = np.arange(len(pts))

        active_pts = pts[active_idx]
        components = self._connected_components(active_pts)

        regions = []
        region_id = 0
        for comp in components:
            if len(comp) < self.min_cluster_pts:
                continue
            orig_indices = active_idx[comp]
            c_pts = pts[orig_indices]
            c_scores = score[orig_indices]
            x_min, y_min = np.min(c_pts, axis=0)
            x_max, y_max = np.max(c_pts, axis=0)
            cx, cy = np.mean(c_pts, axis=0)
            bw = max(12.0, float(x_max - x_min))
            bh = max(12.0, float(y_max - y_min))
            unique_entities = len(np.unique(entity_ids[orig_indices]))
            regions.append({
                'region_id': region_id,
                'cx': round(float(cx), 2),
                'cy': round(float(cy), 2),
                'w': round(bw, 2),
                'h': round(bh, 2),
                'area': round(bw * bh, 2),
                'mean_stress': round(float(np.mean(c_scores)), 4),
                'peak_stress': round(float(np.max(c_scores)), 4),
                'num_points': int(len(comp)),
                'entity_fragments': int(unique_entities),
            })
            region_id += 1

        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._publish_regions(regions, stamp_s)

    def _publish_regions(self, regions: list, stamp_s: float):
        payload = {
            'timestamp': stamp_s if stamp_s > 0 else self.get_clock().now().nanoseconds * 1e-9,
            'num_regions': len(regions),
            'regions': regions,
        }
        self.clusters_pub.publish(String(data=json.dumps(payload)))

        max_stress = max((r['peak_stress'] for r in regions), default=0.0)
        mean_area = float(np.mean([r['area'] for r in regions])) if regions else 0.0
        metrics = Float32MultiArray()
        metrics.data = [float(len(regions)), float(max_stress), float(mean_area)]
        self.metrics_pub.publish(metrics)


def main(args=None):
    rclpy.init(args=args)
    node = ClusteringAndRegionFormationNode()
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
