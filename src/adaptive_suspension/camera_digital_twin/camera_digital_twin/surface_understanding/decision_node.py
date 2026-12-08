import json
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String


class DecisionNode(Node):
    """Predictive suspension damping controller driven by surface estimation & TTI."""

    def __init__(self):
        super().__init__('decision_node')

        self.declare_parameter('damping_baseline', 1400.0)
        self.declare_parameter('damping_min', 600.0)
        self.declare_parameter('damping_max', 4500.0)
        self.declare_parameter('kp', 900.0)
        self.declare_parameter('kd', 180.0)
        self.declare_parameter('preload_tti_s', 1.5)
        self.declare_parameter('impact_tti_s', 0.45)
        self.declare_parameter('recovery_hold_s', 0.8)

        self.c_base = float(self.get_parameter('damping_baseline').value)
        self.c_min = float(self.get_parameter('damping_min').value)
        self.c_max = float(self.get_parameter('damping_max').value)
        self.kp = float(self.get_parameter('kp').value)
        self.kd = float(self.get_parameter('kd').value)
        self.preload_tti = float(self.get_parameter('preload_tti_s').value)
        self.impact_tti = float(self.get_parameter('impact_tti_s').value)
        self.recovery_hold = float(self.get_parameter('recovery_hold_s').value)

        self.state = 'CRUISE'
        self.prev_roughness = 0.0
        self.prev_time = time.monotonic()
        self.impact_expiry = 0.0
        self.latest_estimation = {}

        self.est_sub = self.create_subscription(String, '/surface/estimation', self.est_callback, 10)
        self.rough_sub = self.create_subscription(Float32, '/surface/roughness', self.rough_callback, 10)

        self.cmd_pub = self.create_publisher(Float32, '/suspension/damping_command', 10)
        self.decision_pub = self.create_publisher(String, '/suspension/decision', 10)

        self.timer = self.create_timer(0.05, self.control_tick)
        self.get_logger().info('Predictive Suspension Decision Node online.')

    def est_callback(self, msg: String):
        try:
            self.latest_estimation = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def rough_callback(self, msg: Float32):
        self.latest_estimation.setdefault('roughness_index', float(msg.data))
        self.latest_estimation['roughness_index'] = float(msg.data)

    def control_tick(self):
        now = time.monotonic()
        dt = max(1e-3, now - self.prev_time)
        self.prev_time = now

        roughness = float(self.latest_estimation.get('roughness_index', 0.0))
        d_rough = (roughness - self.prev_roughness) / dt
        self.prev_roughness = roughness

        dom = self.latest_estimation.get('dominant_hazard')
        tti = float(dom.get('tti_s', 9.9)) if isinstance(dom, dict) else 9.9
        severity = float(dom.get('severity', 0.0)) if isinstance(dom, dict) else 0.0
        hazard_id = int(dom.get('track_id', -1)) if isinstance(dom, dict) else -1

        reason = 'nominal_cruise'
        if dom and tti <= self.impact_tti and severity >= 0.2:
            self.state = 'IMPACT_ABSORB'
            self.impact_expiry = now + self.recovery_hold
            reason = f'imminent_hazard_{hazard_id}_tti_{tti:.2f}s'
        elif now < self.impact_expiry:
            self.state = 'RECOVERY'
            reason = 'post_impact_stabilization'
        elif dom and tti <= self.preload_tti and severity >= 0.15:
            self.state = 'PRE_LOAD'
            reason = f'approaching_hazard_{hazard_id}'
        else:
            self.state = 'CRUISE'

        ff_boost = 0.0
        if self.state == 'PRE_LOAD':
            ff_boost = 700.0 + 1100.0 * severity
        elif self.state == 'IMPACT_ABSORB':
            ff_boost = 1400.0 + 1600.0 * severity
        elif self.state == 'RECOVERY':
            ff_boost = 500.0

        fb_term = self.kp * roughness + self.kd * max(0.0, d_rough)
        damping = max(self.c_min, min(self.c_max, self.c_base + fb_term + ff_boost))
        pwm = int(round(((damping - self.c_min) / max(1.0, self.c_max - self.c_min)) * 255.0))

        self.cmd_pub.publish(Float32(data=float(damping)))
        self.decision_pub.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'state': self.state,
            'damping_ns_per_m': round(damping, 2),
            'pwm': pwm,
            'roughness_index': round(roughness, 4),
            'active_hazard_id': hazard_id,
            'tti_s': round(tti, 3),
            'reason': reason,
        })))


def main(args=None):
    rclpy.init(args=args)
    node = DecisionNode()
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
