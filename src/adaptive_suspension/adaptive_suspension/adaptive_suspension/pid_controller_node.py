import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32
import json
import time

from .topics import (
    TOPIC_PREDETECTION, TOPIC_ROAD_ROUGHNESS, TOPIC_VEHICLE_SPEED,
    TOPIC_DAMPING_CMD, TOPIC_PID_DEBUG,
    make_pid_debug
)


class PIDController:
    def __init__(self, kp, ki, kd, setpoint,
                 output_min, output_max, integral_clamp,
                 dt=0.02, derivative_filter_alpha=0.7):

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.out_min = output_min
        self.out_max = output_max
        self.integral_clamp = integral_clamp
        self.dt = dt
        self.df_alpha = derivative_filter_alpha

        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_derivative = 0.0

        self.p_term = 0.0
        self.i_term = 0.0
        self.d_term = 0.0

    def update(self, measurement: float) -> float:
        error = self.setpoint - measurement

        # P
        self.p_term = self.kp * error

        # I (anti-windup)
        self._integral += error * self.dt
        self._integral = max(-self.integral_clamp,
                            min(self.integral_clamp, self._integral))
        self.i_term = self.ki * self._integral

        # D (filtered)
        raw_derivative = (error - self._prev_error) / max(self.dt, 1e-6)
        filtered_d = (self.df_alpha * raw_derivative +
                      (1.0 - self.df_alpha) * self._prev_derivative)

        self.d_term = self.kd * filtered_d

        self._prev_derivative = filtered_d
        self._prev_error = error

        return self.p_term + self.i_term + self.d_term

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_derivative = 0.0


class PIDControllerNode(Node):
    def __init__(self):
        super().__init__('pid_controller_node')

        # ── Parameters ─────────────────────────────
        self.declare_parameter('kp', 1.8)
        self.declare_parameter('ki', 0.12)
        self.declare_parameter('kd', 0.35)

        self.declare_parameter('damping_min', 500.0)
        self.declare_parameter('damping_max', 5000.0)
        self.declare_parameter('damping_default', 1500.0)

        self.declare_parameter('setpoint', 0.0)
        self.declare_parameter('integral_clamp', 300.0)
        self.declare_parameter('control_hz', 50)

        self.declare_parameter('severity_multipliers', [1.0, 1.4, 2.2, 3.5])
        self.declare_parameter('recovery_time_s', 1.5)

        # NEW
        self.declare_parameter('speed_gain', 0.05)
        self.declare_parameter('predetection_boost', 800.0)

        # ── Load params ────────────────────────────
        kp = self.get_parameter('kp').value
        ki = self.get_parameter('ki').value
        kd = self.get_parameter('kd').value

        self.damp_min = self.get_parameter('damping_min').value
        self.damp_max = self.get_parameter('damping_max').value
        self.damp_default = self.get_parameter('damping_default').value

        setpoint = self.get_parameter('setpoint').value
        intg_clamp = self.get_parameter('integral_clamp').value
        control_hz = self.get_parameter('control_hz').value

        self.sev_mult = self.get_parameter('severity_multipliers').value
        self.recovery_time = self.get_parameter('recovery_time_s').value

        self.speed_gain = self.get_parameter('speed_gain').value
        self.predetect_boost = self.get_parameter('predetection_boost').value

        dt = 1.0 / control_hz

        # ── PID ───────────────────────────────────
        self.pid = PIDController(
            kp, ki, kd,
            setpoint,
            self.damp_min, self.damp_max,
            intg_clamp,
            dt
        )

        # ── State ─────────────────────────────────
        self._roughness = 0.0
        self._speed = 0.0
        self._active_severity = 0
        self._bump_expiry = 0.0
        self._last_damping = self.damp_default

        # ── Subscribers ───────────────────────────
        self.create_subscription(
            String, TOPIC_PREDETECTION, self.predetection_callback, 10)

        self.create_subscription(
            Float32, TOPIC_ROAD_ROUGHNESS, self.roughness_callback, 10)

        self.create_subscription(
            Float32, TOPIC_VEHICLE_SPEED, self.speed_callback, 10)

        # ── Publishers ────────────────────────────
        self.pub_damping = self.create_publisher(Float32, TOPIC_DAMPING_CMD, 10)
        self.pub_debug = self.create_publisher(String, TOPIC_PID_DEBUG, 10)

        # ── Timer ─────────────────────────────────
        self.timer = self.create_timer(dt, self.control_loop)

        self.get_logger().info("Improved PID controller ready")

    # ── Callbacks ─────────────────────────────────

    def roughness_callback(self, msg):
        self._roughness = float(msg.data)

    def speed_callback(self, msg):
        self._speed = float(msg.data)

    def predetection_callback(self, msg):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        bumps = data.get('bumps', [])
        if not bumps:
            return

        max_sev = max(b.get('severity', 0) for b in bumps)

        self._active_severity = max(self._active_severity, max_sev)
        self._bump_expiry = time.time() + self.recovery_time

    # ── Control Loop ──────────────────────────────

    def control_loop(self):
        now = time.time()

        # Reset severity after bump passes
        if now > self._bump_expiry:
            self._active_severity = 0

        # ── PID (feedback)
        pid_out = self.pid.update(self._roughness)

        # ── Base damping
        damping = self.damp_default + pid_out

        # ── Speed scaling (VERY IMPORTANT)
        speed_factor = 1.0 + self.speed_gain * self._speed
        damping *= speed_factor

        # ── Predetection boost (feedforward)
        sev = max(0, min(3, self._active_severity))
        multiplier = self.sev_mult[sev] if sev < len(self.sev_mult) else 1.0

        damping += self.predetect_boost * (multiplier - 1.0)

        # ── Clamp
        damping = max(self.damp_min, min(self.damp_max, damping))

        # ── Smooth recovery
        if self._active_severity == 0:
            alpha = 0.05
            damping = alpha * self.damp_default + (1 - alpha) * self._last_damping

        self._last_damping = damping

        # ── Publish
        self.pub_damping.publish(Float32(data=float(damping)))

        debug = make_pid_debug(
            p=self.pid.p_term,
            i=self.pid.i_term,
            d=self.pid.d_term,
            error=self.pid.setpoint - self._roughness,
            output=damping,
            setpoint=self.pid.setpoint,
        )

        self.pub_debug.publish(String(data=debug))


def main(args=None):
    rclpy.init(args=args)
    node = PIDControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()