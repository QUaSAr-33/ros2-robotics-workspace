import json
import math
import time
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from std_msgs.msg import String


class TrackingNode(Node):
    """Tracks detected target across frames with persistent track ID and raw velocity."""

    def __init__(self):
        super().__init__('tracking_node')
        self.declare_parameter('max_jump_px', 160.0)
        self.max_jump = float(self.get_parameter('max_jump_px').value)

        self.track_id = 1
        self.prev_x = None
        self.prev_y = None
        self.prev_t = None
        self.hits = 0

        self.sub = self.create_subscription(Point, '/object/position', self.pos_callback, 10)
        self.pub = self.create_publisher(String, '/object/tracked', 10)
        self.get_logger().info('Motion Prediction tracking_node started.')

    def pos_callback(self, msg: Point):
        now = time.monotonic()
        x, y = float(msg.x), float(msg.y)
        vx, vy = 0.0, 0.0

        if self.prev_x is not None and self.prev_t is not None:
            dt = max(1e-3, now - self.prev_t)
            dist = math.hypot(x - self.prev_x, y - self.prev_y)
            if dist > self.max_jump:
                self.track_id += 1
                self.hits = 1
            else:
                vx = (x - self.prev_x) / dt
                vy = (y - self.prev_y) / dt
                self.hits += 1
        else:
            self.hits = 1

        self.prev_x, self.prev_y, self.prev_t = x, y, now
        payload = {
            'timestamp': time.time(),
            'track_id': self.track_id,
            'hits': self.hits,
            'x': round(x, 3),
            'y': round(y, 3),
            'vx_raw': round(vx, 3),
            'vy_raw': round(vy, 3),
        }
        self.pub.publish(String(data=json.dumps(payload)))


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
