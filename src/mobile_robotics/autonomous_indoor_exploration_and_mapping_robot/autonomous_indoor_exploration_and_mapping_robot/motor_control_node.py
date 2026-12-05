import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray, String
from rclpy.time import Time
import math
import json

class PIDController:
    """Standard discrete-time PID controller for closed-loop wheel velocity."""
    def __init__(self, kp, ki, kd, max_output):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = max_output
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, setpoint, measured, dt):
        if dt <= 0.0: return 0.0
        
        error = setpoint - measured
        self.integral += error * dt
        
        # Anti-windup clamping
        self.integral = max(min(self.integral, self.max_output), -self.max_output)
        
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
        
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        return max(min(output, self.max_output), -self.max_output)

class MotorControlNode(Node):
    def __init__(self):
        super().__init__('motor_control_node')

        # --- Physical Robot Parameters ---
        self.declare_parameter('track_width_m', 0.35)     # Distance between wheels (L)
        self.declare_parameter('wheel_radius_m', 0.05)    # Wheel radius (R)
        self.declare_parameter('max_linear_vel', 1.0)     # m/s
        self.declare_parameter('max_angular_vel', 2.0)    # rad/s
        
        # --- 2 & 3. Time-Based Acceleration Limits ---
        self.declare_parameter('max_accel', 0.5)          # m/s^2
        self.declare_parameter('max_decel', 1.0)          # m/s^2 (Brake harder than we accelerate)
        
        # --- 1. PID Tuning ---
        self.declare_parameter('kp', 1.5)
        self.declare_parameter('ki', 0.2)
        self.declare_parameter('kd', 0.05)

        # --- 6. Time & Watchdogs ---
        self.declare_parameter('watchdog_timeout_sec', 0.5)
        self.declare_parameter('control_loop_hz', 50.0)

        # Load Params
        self.L = self.get_parameter('track_width_m').value
        self.R = self.get_parameter('wheel_radius_m').value
        self.max_v = self.get_parameter('max_linear_vel').value
        self.max_w = self.get_parameter('max_angular_vel').value
        self.accel = self.get_parameter('max_accel').value
        self.decel = self.get_parameter('max_decel').value
        self.timeout = self.get_parameter('watchdog_timeout_sec').value

        # --- State Variables ---
        # 4. Moving to metric velocities (m/s) instead of raw 0-1 speeds
        self.target_v_l = 0.0
        self.target_v_r = 0.0
        self.current_v_l = 0.0
        self.current_v_r = 0.0
        
        # 5. Encoder Feedback (Measured)
        self.measured_v_l = 0.0
        self.measured_v_r = 0.0

        # Controllers
        kp, ki, kd = [self.get_parameter(p).value for p in ['kp', 'ki', 'kd']]
        self.pid_l = PIDController(kp, ki, kd, 1.0) # Assuming 1.0 is max PWM/effort
        self.pid_r = PIDController(kp, ki, kd, 1.0)

        # 6. Time & Priorities
        now = self.get_clock().now()
        self.last_nav_time = now
        self.last_teleop_time = now
        self.last_control_time = now
        
        # 8. Hardware State
        self.hardware_fault = False
        self.fault_reason = ""

        # --- Subscriptions (9. Using Standard ROS Types) ---
        self.sub_nav = self.create_subscription(Twist, '/cmd_vel', self.nav_callback, 10)
        self.sub_teleop = self.create_subscription(Twist, '/teleop/cmd_vel', self.teleop_callback, 10)
        self.sub_encoders = self.create_subscription(Float64MultiArray, '/hardware/encoders', self.encoder_callback, 10)
        self.sub_status = self.create_subscription(String, '/hardware/status', self.status_callback, 10)

        # --- Publishers ---
        # Outputting raw effort/PWM [-1.0 to 1.0] to the micro-controller
        self.pub_effort = self.create_publisher(Float64MultiArray, '/hardware/motor_effort', 10)

        # --- Control Loop ---
        self.create_timer(1.0 / self.get_parameter('control_loop_hz').value, self.control_loop)

        self.get_logger().info("Closed-Loop Kinematic Motor Controller Started")

    def nav_callback(self, msg: Twist):
        self.last_nav_time = self.get_clock().now()
        # 7. Arbitration: Ignore Nav if Teleop is active
        if self.is_teleop_active():
            return
        self.process_twist(msg)

    def teleop_callback(self, msg: Twist):
        self.last_teleop_time = self.get_clock().now()
        self.process_twist(msg)

    def encoder_callback(self, msg: Float64MultiArray):
        """5. Receives actual wheel velocities (m/s) from hardware encoders"""
        if len(msg.data) >= 2:
            self.measured_v_l = msg.data[0]
            self.measured_v_r = msg.data[1]

    def status_callback(self, msg: String):
        """8. Hardware Fault Awareness"""
        try:
            status = json.loads(msg.data)
            if status.get("error_code", 0) > 0:
                self.hardware_fault = True
                self.fault_reason = status.get("message", "Unknown hardware error")
                self.get_logger().error(f"HARDWARE FAULT: {self.fault_reason}")
            else:
                self.hardware_fault = False
        except Exception:
            pass

    def is_teleop_active(self):
        """Returns True if a teleop command was received in the last 1.0 seconds"""
        dt = (self.get_clock().now() - self.last_teleop_time).nanoseconds / 1e9
        return dt < 1.0

    def process_twist(self, msg: Twist):
        """4. Differential Kinematics: Converts v and w to wheel speeds (m/s)"""
        v = max(min(msg.linear.x, self.max_v), -self.max_v)
        w = max(min(msg.angular.z, self.max_w), -self.max_w)

        # Differential Drive Equations allowing for curved turning
        self.target_v_l = v - (w * self.L / 2.0)
        self.target_v_r = v + (w * self.L / 2.0)

    def control_loop(self):
        now = self.get_clock().now()
        dt = (now - self.last_control_time).nanoseconds / 1e9
        self.last_control_time = now

        # Watchdog: If no valid command in timeout, force targets to zero
        time_since_nav = (now - self.last_nav_time).nanoseconds / 1e9
        if time_since_nav > self.timeout and not self.is_teleop_active():
            self.target_v_l, self.target_v_r = 0.0, 0.0

        # Safety Override: Hardware Faults force absolute stop
        if self.hardware_fault:
            self.target_v_l, self.target_v_r = 0.0, 0.0

        # --- 2 & 3. Time-Based Acceleration Limiting ---
        # Clamp the change in velocity to strict physics parameters
        max_dv_accel = self.accel * dt
        max_dv_decel = self.decel * dt

        def apply_accel_limit(current, target):
            error = target - current
            if target == 0.0 or (target > 0 and current < 0) or (target < 0 and current > 0):
                # Decelerating or reversing
                limit = max_dv_decel
            else:
                # Accelerating
                limit = max_dv_accel
            
            return current + max(min(error, limit), -limit)

        self.current_v_l = apply_accel_limit(self.current_v_l, self.target_v_l)
        self.current_v_r = apply_accel_limit(self.current_v_r, self.target_v_r)

        # --- 1. Closed-Loop PID ---
        # Calculate raw PWM/effort needed to achieve the target m/s
        effort_l = self.pid_l.update(self.current_v_l, self.measured_v_l, dt)
        effort_r = self.pid_r.update(self.current_v_r, self.measured_v_r, dt)

        # If we have no target and robot has roughly stopped, kill effort to prevent PID buzzing
        if self.target_v_l == 0.0 and abs(self.measured_v_l) < 0.05: effort_l = 0.0
        if self.target_v_r == 0.0 and abs(self.measured_v_r) < 0.05: effort_r = 0.0

        # --- Publish Hardware Command ---
        msg = Float64MultiArray()
        msg.data = [float(effort_l), float(effort_r)]
        self.pub_effort.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    try:
        node = MotorControlNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if 'node' in locals():
            # Emergency Stop on shutdown
            msg = Float64MultiArray()
            msg.data = [0.0, 0.0]
            node.pub_effort.publish(msg)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()