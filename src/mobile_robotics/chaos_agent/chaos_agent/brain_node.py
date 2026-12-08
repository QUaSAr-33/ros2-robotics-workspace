import json
import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class BrainNode(Node):
    """Target-reactive turret FSM:
    - yellow_ball : FOLLOW_YELLOW (smooth steady servo tracking)
    - person      : CHAOS_WEIRD   (erratic multi-frequency jitter & taunting motion)
    - red_ball    : ATTACK_RED    (precision lock + flywheel projectile launch)
    - none        : SCAN_IDLE     (calm pan sweep)
    """

    PRIORITY = {'red_ball': 3, 'person': 2, 'yellow_ball': 1}
    BEHAVIOR_MAP = {
        'red_ball': 'ATTACK_RED',
        'person': 'CHAOS_WEIRD',
        'yellow_ball': 'FOLLOW_YELLOW',
    }

    def __init__(self):
        super().__init__('brain_node')
        self.declare_parameter('idle_timeout_s', 1.2)
        self.declare_parameter('fire_aim_tolerance', 0.14)
        self.idle_timeout = float(self.get_parameter('idle_timeout_s').value)
        self.fire_tol = float(self.get_parameter('fire_aim_tolerance').value)

        self.latest_targets = []
        self.last_target_time = 0.0

        self.sub = self.create_subscription(String, '/tracked_targets', self.targets_callback, 10)
        self.pub = self.create_publisher(String, '/brain/decision', 10)
        self.timer = self.create_timer(0.05, self.decide_tick)
        self.get_logger().info('Chaos Agent Turret Brain Node Started (20 Hz FSM)')

    def targets_callback(self, msg: String):
        try:
            payload = json.loads(msg.data)
            targets = payload.get('targets', [])
            self.latest_targets = targets
            if targets:
                self.last_target_time = time.monotonic()
        except json.JSONDecodeError:
            pass

    def decide_tick(self):
        now = time.monotonic()
        if not self.latest_targets or (now - self.last_target_time) > self.idle_timeout:
            decision = {
                'timestamp': time.time(),
                'behavior': 'SCAN_IDLE',
                'target_id': -1,
                'target_type': 'none',
                'target_x': 0.5,
                'target_y': 0.5,
                'error_x': 0.0,
                'error_y': 0.0,
                'fire_requested': False,
                'chaos_intensity': 0.0,
            }
        else:
            best = max(
                self.latest_targets,
                key=lambda t: (self.PRIORITY.get(t.get('type', ''), 0), t.get('conf', 0.0)),
            )
            t_type = best.get('type', 'unknown')
            tx = float(best.get('x', 0.5))
            ty = float(best.get('y', 0.5))
            err_x = 0.5 - tx
            err_y = 0.5 - ty
            behavior = self.BEHAVIOR_MAP.get(t_type, 'SCAN_IDLE')

            aim_dist = math.hypot(err_x, err_y)
            fire_req = (behavior == 'ATTACK_RED')
            chaos_val = 1.0 if behavior == 'CHAOS_WEIRD' else 0.0

            decision = {
                'timestamp': time.time(),
                'behavior': behavior,
                'target_id': int(best.get('id', -1)),
                'target_type': t_type,
                'target_x': round(tx, 4),
                'target_y': round(ty, 4),
                'error_x': round(err_x, 4),
                'error_y': round(err_y, 4),
                'fire_requested': fire_req,
                'chaos_intensity': chaos_val,
            }

        self.pub.publish(String(data=json.dumps(decision)))


def main(args=None):
    rclpy.init(args=args)
    node = BrainNode()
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
