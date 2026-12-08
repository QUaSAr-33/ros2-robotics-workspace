import json
import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TrackingNode(Node):
    """Associates normalized perception detections across frames into tracked targets."""

    def __init__(self):
        super().__init__('tracking_node')
        self.declare_parameter('max_match_dist', 0.25)
        self.declare_parameter('alpha', 0.6)

        self.max_match_dist = float(self.get_parameter('max_match_dist').value)
        self.alpha = float(self.get_parameter('alpha').value)

        # Subscribe to /data (JSON list published by perception_node)
        self.subscription = self.create_subscription(String, '/data', self.callback, 10)
        self.publisher_ = self.create_publisher(String, '/tracked_targets', 10)

        self.targets = {}
        self.next_id = 0
        self.get_logger().info('Chaos Agent Tracking Node Started')

    def callback(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        if isinstance(data, list):
            detections = data
        elif isinstance(data, dict):
            detections = data.get('objects', data.get('detections', []))
        else:
            return

        updated_targets = {}
        for det in detections:
            best_id = None
            best_dist = float('inf')

            for tid, trk in self.targets.items():
                if trk.get('type') != det.get('type'):
                    continue
                dist = self.distance(det, trk)
                if dist < best_dist and dist < self.max_match_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is not None:
                updated_targets[best_id] = self.update_target(self.targets[best_id], det)
            else:
                tid = self.next_id
                self.next_id += 1
                updated_targets[tid] = self.create_target(tid, det)

        self.targets = updated_targets
        out = {
            'timestamp': time.time(),
            'count': len(self.targets),
            'targets': list(self.targets.values()),
        }
        self.publisher_.publish(String(data=json.dumps(out)))

    def create_target(self, tid: int, det: dict) -> dict:
        return {
            'id': tid,
            'type': det.get('type', 'unknown'),
            'x': float(det.get('x', 0.5)),
            'y': float(det.get('y', 0.5)),
            'vx': 0.0,
            'vy': 0.0,
            'conf': float(det.get('conf', 1.0)),
            'hits': 1,
            'last_time': time.time(),
        }

    def update_target(self, old: dict, det: dict) -> dict:
        now = time.time()
        dt = max(1e-3, now - old['last_time'])
        x = self.alpha * float(det.get('x', 0.5)) + (1.0 - self.alpha) * old['x']
        y = self.alpha * float(det.get('y', 0.5)) + (1.0 - self.alpha) * old['y']
        vx = (x - old['x']) / dt
        vy = (y - old['y']) / dt

        return {
            'id': old['id'],
            'type': det.get('type', old['type']),
            'x': round(x, 4),
            'y': round(y, 4),
            'vx': round(vx, 4),
            'vy': round(vy, 4),
            'conf': float(det.get('conf', old.get('conf', 1.0))),
            'hits': int(old.get('hits', 1)) + 1,
            'last_time': now,
        }

    def distance(self, det: dict, target: dict) -> float:
        return math.hypot(float(det.get('x', 0.0)) - target['x'], float(det.get('y', 0.0)) - target['y'])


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
