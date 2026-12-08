import json
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.optimize import linear_sum_assignment
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class VisionTrack:
    def __init__(self, track_id: int, label: str, cx: float, cy: float, w: float, h: float, score: float, now: float):
        self.id = track_id
        self.label = label
        self.cx = cx
        self.cy = cy
        self.w = w
        self.h = h
        self.vx = 0.0
        self.vy = 0.0
        self.score = score
        self.hits = 1
        self.misses = 0
        self.last_t = now

    def predict(self, dt: float):
        self.cx += self.vx * dt
        self.cy += self.vy * dt
        self.misses += 1

    def update(self, cx: float, cy: float, w: float, h: float, score: float, now: float):
        dt = max(1e-3, now - self.last_t)
        self.vx = 0.6 * ((cx - self.cx) / dt) + 0.4 * self.vx
        self.vy = 0.6 * ((cy - self.cy) / dt) + 0.4 * self.vy
        self.cx = cx
        self.cy = cy
        self.w = w
        self.h = h
        self.score = score
        self.hits += 1
        self.misses = 0
        self.last_t = now


class TrackingNode(Node):
    """Multi-object tracker associating Detection2DArray targets across frames."""

    def __init__(self):
        super().__init__('tracking_node')
        self.declare_parameter('max_match_dist_px', 100.0)
        self.declare_parameter('max_misses', 10)
        self.max_dist = float(self.get_parameter('max_match_dist_px').value)
        self.max_misses = int(self.get_parameter('max_misses').value)

        self.tracks = {}
        self.next_id = 1
        self.last_t = time.monotonic()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.sub = self.create_subscription(Detection2DArray, '/vision/detections', self.det_callback, qos)
        self.tracks_pub = self.create_publisher(Detection2DArray, '/vision/tracks', qos)
        self.json_pub = self.create_publisher(String, '/vision/tracks_json', 10)
        self.get_logger().info('Advanced Vision TrackingNode started.')

    def det_callback(self, msg: Detection2DArray):
        now = time.monotonic()
        dt = max(1e-3, min(0.5, now - self.last_t))
        self.last_t = now

        track_ids = list(self.tracks.keys())
        for tid in track_ids:
            self.tracks[tid].predict(dt)

        dets = []
        for d in msg.detections:
            if not d.results:
                continue
            dets.append((
                d.results[0].hypothesis.class_id,
                d.bbox.center.position.x,
                d.bbox.center.position.y,
                d.bbox.size_x,
                d.bbox.size_y,
                d.results[0].hypothesis.score,
            ))

        matched = set()
        if track_ids and dets:
            cost = np.full((len(track_ids), len(dets)), 1e6, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                trk = self.tracks[tid]
                for di, det in enumerate(dets):
                    if trk.label != det[0]:
                        continue
                    dist = float(np.hypot(trk.cx - det[1], trk.cy - det[2]))
                    if dist <= self.max_dist:
                        cost[ti, di] = dist
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < self.max_dist:
                    _, cx, cy, w, h, score = dets[c]
                    self.tracks[track_ids[r]].update(cx, cy, w, h, score, now)
                    matched.add(c)

        for di, det in enumerate(dets):
            if di not in matched:
                label, cx, cy, w, h, score = det
                self.tracks[self.next_id] = VisionTrack(self.next_id, label, cx, cy, w, h, score, now)
                self.next_id += 1

        for tid in list(self.tracks.keys()):
            if self.tracks[tid].misses > self.max_misses:
                del self.tracks[tid]

        out_arr = Detection2DArray()
        out_arr.header = msg.header
        out_json = []
        for tid, trk in self.tracks.items():
            d = Detection2D()
            d.header = msg.header
            d.bbox.center.position.x = float(trk.cx)
            d.bbox.center.position.y = float(trk.cy)
            d.bbox.size_x = float(trk.w)
            d.bbox.size_y = float(trk.h)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = f'{trk.label}|{tid}'
            hyp.hypothesis.score = float(trk.score)
            hyp.pose.pose.position.x = float(trk.vx)
            hyp.pose.pose.position.y = float(trk.vy)
            d.results.append(hyp)
            out_arr.detections.append(d)
            out_json.append({
                'id': tid,
                'label': trk.label,
                'cx': round(trk.cx, 1),
                'cy': round(trk.cy, 1),
                'vx': round(trk.vx, 1),
                'vy': round(trk.vy, 1),
                'hits': trk.hits,
            })

        self.tracks_pub.publish(out_arr)
        self.json_pub.publish(String(data=json.dumps({'active_tracks': len(out_json), 'tracks': out_json})))


def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()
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
