import json
import time
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.optimize import linear_sum_assignment
from std_msgs.msg import Float32MultiArray, String


class RegionKalmanTrack:
    """Constant-velocity 2D Kalman tracker for road anomaly regions."""

    def __init__(self, track_id: int, region: dict, timestamp: float):
        self.track_id = track_id
        self.x = np.array([[region['cx']], [region['cy']], [0.0], [20.0]], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 100.0, 100.0])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.R = np.diag([16.0, 16.0])
        self.w = region['w']
        self.h = region['h']
        self.area = region['area']
        self.peak_stress = region['peak_stress']
        self.mean_stress = region['mean_stress']
        self.hits = 1
        self.misses = 0
        self.last_time = timestamp

    def predict(self, dt: float):
        dt = max(0.005, min(dt, 0.5))
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        Q = np.diag([4.0, 4.0, 30.0, 30.0]) * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.misses += 1

    def update(self, region: dict, timestamp: float):
        z = np.array([[region['cx']], [region['cy']]], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.w = 0.6 * region['w'] + 0.4 * self.w
        self.h = 0.6 * region['h'] + 0.4 * self.h
        self.area = self.w * self.h
        self.peak_stress = 0.7 * region['peak_stress'] + 0.3 * self.peak_stress
        self.mean_stress = 0.7 * region['mean_stress'] + 0.3 * self.mean_stress
        self.hits += 1
        self.misses = 0
        self.last_time = timestamp


class TemporalTrackerNode(Node):
    """Associates clustered hazard regions across time and estimates TTI."""

    def __init__(self):
        super().__init__('temporal_tracker_node')

        self.declare_parameter('max_match_dist_px', 90.0)
        self.declare_parameter('max_misses', 8)
        self.declare_parameter('min_hits', 2)
        self.declare_parameter('image_height', 480.0)

        self.max_match_dist = float(self.get_parameter('max_match_dist_px').value)
        self.max_misses = int(self.get_parameter('max_misses').value)
        self.min_hits = int(self.get_parameter('min_hits').value)
        self.img_h = float(self.get_parameter('image_height').value)

        self.tracks = {}
        self.next_id = 1
        self.last_ts = None

        self.sub = self.create_subscription(String, '/temporal/clusters', self.clusters_callback, 10)
        self.tracks_pub = self.create_publisher(String, '/temporal/tracked_hazards', 10)
        self.array_pub = self.create_publisher(Float32MultiArray, '/temporal/tracks_array', 10)

        self.get_logger().info('Temporal Tracker Node online.')

    def clusters_callback(self, msg: String):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        now = float(payload.get('timestamp', time.time()))
        dt = (now - self.last_ts) if self.last_ts is not None else 0.033
        self.last_ts = now

        regions = payload.get('regions', [])
        track_ids = list(self.tracks.keys())
        for tid in track_ids:
            self.tracks[tid].predict(dt)

        matched_dets = set()
        if track_ids and regions:
            cost = np.full((len(track_ids), len(regions)), 1e6, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                trk = self.tracks[tid]
                for ri, reg in enumerate(regions):
                    dist = float(np.hypot(trk.x[0, 0] - reg['cx'], trk.x[1, 0] - reg['cy']))
                    if dist <= self.max_match_dist:
                        cost[ti, ri] = dist
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < self.max_match_dist:
                    self.tracks[track_ids[r]].update(regions[c], now)
                    matched_dets.add(c)

        for ri, reg in enumerate(regions):
            if ri not in matched_dets:
                self.tracks[self.next_id] = RegionKalmanTrack(self.next_id, reg, now)
                self.next_id += 1

        for tid in list(self.tracks.keys()):
            if self.tracks[tid].misses > self.max_misses:
                del self.tracks[tid]

        out_tracks = []
        flat_arr = []
        for tid, trk in self.tracks.items():
            if trk.hits < self.min_hits and len(self.tracks) > 1:
                continue
            cx, cy = float(trk.x[0, 0]), float(trk.x[1, 0])
            vx, vy = float(trk.x[2, 0]), float(trk.x[3, 0])
            dist_to_bottom = max(0.0, self.img_h - cy)
            tti_s = min(9.9, dist_to_bottom / max(vy, 10.0)) if vy > 1.0 else 9.9
            severity = min(1.0, (trk.peak_stress / 50.0) + (trk.area / 12000.0) * 0.4)
            out_tracks.append({
                'track_id': int(tid),
                'cx': round(cx, 2),
                'cy': round(cy, 2),
                'w': round(float(trk.w), 2),
                'h': round(float(trk.h), 2),
                'vx': round(vx, 2),
                'vy': round(vy, 2),
                'hits': int(trk.hits),
                'misses': int(trk.misses),
                'peak_stress': round(float(trk.peak_stress), 4),
                'severity': round(float(severity), 4),
                'tti_s': round(float(tti_s), 3),
            })
            flat_arr.extend([
                float(tid), cx, cy, vx, vy, float(severity), float(tti_s)
            ])

        self.tracks_pub.publish(String(data=json.dumps({
            'timestamp': now,
            'active_tracks': len(out_tracks),
            'tracks': out_tracks,
        })))

        arr_msg = Float32MultiArray()
        arr_msg.data = flat_arr
        self.array_pub.publish(arr_msg)


def main(args=None):
    rclpy.init(args=args)
    node = TemporalTrackerNode()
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
