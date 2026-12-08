import json
import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, String


class ControlNode(Node):
    """2-axis pan/tilt servo + flywheel/pusher controller for hardware and simulation.

    Behaviors:
      - SCAN_IDLE     : calm sinusoidal pan scan around 90 deg
      - FOLLOW_YELLOW : smooth tracking of yellow ball
      - CHAOS_WEIRD   : erratic multi-frequency pan/tilt spasms on person detection
      - ATTACK_RED    : fast target lock + flywheel spin-up + projectile trigger
    """

    BEHAVIOR_CODES = {
        'SCAN_IDLE': 0,
        'FOLLOW_YELLOW': 1,
        'CHAOS_WEIRD': 2,
        'ATTACK_RED': 3,
    }

    def __init__(self):
        super().__init__('control_node')
        self.declare_parameter('incremental_servo', False)
        self.declare_parameter('fov_h_deg', 68.0)
        self.declare_parameter('fov_v_deg', 52.0)
        self.declare_parameter('kp_pan_inc', 14.0)
        self.declare_parameter('kp_tilt_inc', 11.0)
        self.declare_parameter('fire_cooldown_s', 0.55)
        self.declare_parameter('spinup_delay_s', 0.35)
        self.declare_parameter('lock_tol_deg', 9.0)

        self.incremental = bool(self.get_parameter('incremental_servo').value)
        self.fov_h = float(self.get_parameter('fov_h_deg').value)
        self.fov_v = float(self.get_parameter('fov_v_deg').value)
        self.kp_pan_inc = float(self.get_parameter('kp_pan_inc').value)
        self.kp_tilt_inc = float(self.get_parameter('kp_tilt_inc').value)
        self.fire_cooldown = float(self.get_parameter('fire_cooldown_s').value)
        self.spinup_delay = float(self.get_parameter('spinup_delay_s').value)
        self.lock_tol = float(self.get_parameter('lock_tol_deg').value)

        self.pan_deg = 90.0
        self.tilt_deg = 90.0
        self.flywheel_on = False
        self.flywheel_start_t = None
        self.last_fire_t = 0.0
        self.shots_cmd_count = 0
        self.t0 = time.monotonic()

        self.sub = self.create_subscription(String, '/brain/decision', self.decision_callback, 10)
        self.cmd_pub = self.create_publisher(String, '/turret/command', 10)
        self.pan_pub = self.create_publisher(Float64, '/turret/pan_cmd', 10)
        self.tilt_pub = self.create_publisher(Float64, '/turret/tilt_cmd', 10)
        self.fire_pub = self.create_publisher(Bool, '/turret/fire', 10)
        self.get_logger().info(f'Chaos Agent Turret Control Node Started (incremental_servo={self.incremental})')

    def decision_callback(self, msg: String):
        try:
            dec = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        now = time.monotonic()
        elapsed = now - self.t0
        behavior = dec.get('behavior', 'SCAN_IDLE')
        err_x = float(dec.get('error_x', 0.0))
        err_y = float(dec.get('error_y', 0.0))
        fire_req = bool(dec.get('fire_requested', False))

        if behavior == 'SCAN_IDLE':
            target_pan = 90.0 + 35.0 * math.sin(elapsed * 0.9)
            target_tilt = 90.0 + 6.0 * math.sin(elapsed * 0.45)
            max_step = 3.5
            flywheel = False
        elif behavior == 'FOLLOW_YELLOW':
            target_pan, target_tilt = self._compute_aim_deg(err_x, err_y)
            max_step = 5.5
            flywheel = False
        elif behavior == 'CHAOS_WEIRD':
            base_pan, base_tilt = self._compute_aim_deg(err_x, err_y)
            jitter_pan = 32.0 * math.sin(elapsed * 13.5) + 16.0 * math.cos(elapsed * 23.0)
            jitter_tilt = 22.0 * math.sin(elapsed * 17.0 + 0.6) + 10.0 * math.sin(elapsed * 29.0)
            target_pan = base_pan + jitter_pan
            target_tilt = base_tilt + jitter_tilt
            max_step = 26.0
            flywheel = (int(elapsed * 7.0) % 3 == 0)
        elif behavior == 'ATTACK_RED':
            target_pan, target_tilt = self._compute_aim_deg(err_x, err_y)
            max_step = 11.0
            flywheel = True
        else:
            target_pan, target_tilt = 90.0, 90.0
            max_step = 4.0
            flywheel = False

        target_pan = max(10.0, min(170.0, target_pan))
        target_tilt = max(20.0, min(150.0, target_tilt))

        self.pan_deg += max(-max_step, min(max_step, target_pan - self.pan_deg))
        self.tilt_deg += max(-max_step, min(max_step, target_tilt - self.tilt_deg))

        if flywheel:
            if not self.flywheel_on:
                self.flywheel_start_t = now
            self.flywheel_on = True
        else:
            self.flywheel_on = False
            self.flywheel_start_t = None

        aim_err = math.hypot(target_pan - self.pan_deg, target_tilt - self.tilt_deg)
        spun_up = (self.flywheel_start_t is not None) and ((now - self.flywheel_start_t) >= self.spinup_delay)
        fire_now = False
        if behavior == 'ATTACK_RED' and fire_req and self.flywheel_on and spun_up:
            if aim_err <= self.lock_tol and (now - self.last_fire_t) >= self.fire_cooldown:
                fire_now = True
                self.last_fire_t = now
                self.shots_cmd_count += 1

        pan_rad = math.radians(self.pan_deg - 90.0)
        tilt_rad = math.radians(90.0 - self.tilt_deg)

        self.pan_pub.publish(Float64(data=float(pan_rad)))
        self.tilt_pub.publish(Float64(data=float(tilt_rad)))
        self.fire_pub.publish(Bool(data=fire_now))
        self.cmd_pub.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'behavior': behavior,
            'behavior_code': self.BEHAVIOR_CODES.get(behavior, 0),
            'target_type': dec.get('target_type', 'none'),
            'target_x': dec.get('target_x', 0.5),
            'target_y': dec.get('target_y', 0.5),
            'pan_deg': round(self.pan_deg, 2),
            'tilt_deg': round(self.tilt_deg, 2),
            'pan_rad': round(pan_rad, 4),
            'tilt_rad': round(tilt_rad, 4),
            'flywheel': self.flywheel_on,
            'fire': fire_now,
            'shots_cmd_count': self.shots_cmd_count,
        })))

    def _compute_aim_deg(self, err_x: float, err_y: float) -> tuple[float, float]:
        if self.incremental:
            return (
                self.pan_deg + self.kp_pan_inc * err_x,
                self.tilt_deg - self.kp_tilt_inc * err_y,
            )
        return (
            90.0 + self.fov_h * err_x,
            90.0 - self.fov_v * err_y,
        )


def main(args=None):
    rclpy.init(args=args)
    node = ControlNode()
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
