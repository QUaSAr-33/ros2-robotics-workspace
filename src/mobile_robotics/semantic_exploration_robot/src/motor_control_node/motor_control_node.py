#!/usr/bin/env python3
"""
motor_control_node.py
=====================
Low-level motor controller for a differential-drive robot.

Subscribes:
  /cmd_vel  (geometry_msgs/Twist)   — from Nav2 / teleoperation

Publishes:
  /motor/left_rpm   (std_msgs/Float32)
  /motor/right_rpm  (std_msgs/Float32)
  /odom             (nav_msgs/Odometry)  — wheel-encoder odometry

Hardware interface:
  - Default: serial to ESP32 / Arduino over USB
  - The ESP32 firmware should accept: "L<rpm> R<rpm>\n" commands
    and reply with: "E<left_ticks> <right_ticks>\n" encoder feedback

Kinematics (differential drive):
  v = (v_r + v_l) / 2         linear velocity
  ω = (v_r - v_l) / wheelbase angular velocity
  v_wheel = rpm * 2π * r / 60

Safety:
  - Emergency stop if /cmd_vel not received within watchdog_s seconds
  - Max speed clamping
  - Ramp limiting (acceleration)

Parameters:
  port            : str   = "/dev/ttyUSB0"
  baud_rate       : int   = 115200
  wheel_radius_m  : float = 0.065
  wheelbase_m     : float = 0.22
  max_rpm         : float = 200.0
  watchdog_s      : float = 0.5
  ramp_rpm_s      : float = 300.0    # max RPM change per second
  ticks_per_rev   : int   = 360
  simulation_mode : bool  = True     # True = no serial port needed
"""

import rclpy
from rclpy.node import Node
import json
import math
import time
import threading
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Float64MultiArray, Header, String
from geometry_msgs.msg import TransformStamped


class MotorControlNode(Node):

    def __init__(self):
        super().__init__("motor_control_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("port",           "/dev/ttyUSB0")
        self.declare_parameter("baud_rate",      115200)
        self.declare_parameter("wheel_radius_m", 0.065)
        self.declare_parameter("wheelbase_m",    0.22)
        self.declare_parameter("max_rpm",        200.0)
        self.declare_parameter("watchdog_s",     0.5)
        self.declare_parameter("ramp_rpm_s",     300.0)
        self.declare_parameter("ticks_per_rev",  360)
        self.declare_parameter("simulation_mode", True)

        p = lambda n: self.get_parameter(n).value
        self.port        = p("port")
        self.baud        = p("baud_rate")
        self.r           = p("wheel_radius_m")
        self.L           = p("wheelbase_m")
        self.max_rpm     = p("max_rpm")
        self.watchdog_s  = p("watchdog_s")
        self.ramp        = p("ramp_rpm_s")
        self.ticks_rev   = p("ticks_per_rev")
        self.sim_mode    = p("simulation_mode")

        # ── State ────────────────────────────────────────────────────────
        self.target_rpm_l  = 0.0
        self.target_rpm_r  = 0.0
        self.current_rpm_l = 0.0
        self.current_rpm_r = 0.0
        self.last_cmd_time = self.get_clock().now()

        # Odometry & teleop arbitration state
        self.odom_x   = 0.0
        self.odom_y   = 0.0
        self.odom_yaw = 0.0
        self.hardware_fault = False
        self.last_teleop_time = self.get_clock().now() - rclpy.duration.Duration(seconds=5.0)

        # ── Serial port ───────────────────────────────────────────────
        self.serial = None
        if not self.sim_mode:
            self._open_serial()

        # ── ROS ──────────────────────────────────────────────────────────
        self.sub_cmd    = self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)
        self.sub_teleop = self.create_subscription(Twist, "/teleop/cmd_vel", self.teleop_callback, 10)
        self.sub_status = self.create_subscription(String, "/hardware/status", self.status_callback, 10)
        self.pub_lrpm   = self.create_publisher(Float32, "/motor/left_rpm",  10)
        self.pub_rrpm   = self.create_publisher(Float32, "/motor/right_rpm", 10)
        self.pub_effort = self.create_publisher(Float64MultiArray, "/hardware/motor_effort", 10)
        self.pub_odom   = self.create_publisher(Odometry, "/odom",           10)

        # TF broadcaster
        try:
            from tf2_ros import TransformBroadcaster
            self.tf_broadcaster = TransformBroadcaster(self)
        except ImportError:
            self.tf_broadcaster = None

        # Control loop at 50 Hz
        self.timer = self.create_timer(0.02, self.control_loop)

        self.get_logger().info(
            f"Motor control node ready — {'SIM' if self.sim_mode else self.port}"
        )

    # ──────────────────────────────────────────────────────────────────
    def _is_teleop_active(self) -> bool:
        return (self.get_clock().now() - self.last_teleop_time).nanoseconds / 1e9 < 1.0

    def status_callback(self, msg: String):
        try:
            self.hardware_fault = int(json.loads(msg.data).get("error_code", 0)) > 0
        except Exception:
            pass

    def teleop_callback(self, msg: Twist):
        self.last_teleop_time = self.get_clock().now()
        self._apply_twist(msg)

    def cmd_vel_callback(self, msg: Twist):
        """Convert Twist → target wheel RPM (yields to active teleop)."""
        if self._is_teleop_active():
            return
        self._apply_twist(msg)

    def _apply_twist(self, msg: Twist):
        v  = msg.linear.x
        w  = msg.angular.z

        v_l = v - w * self.L / 2.0
        v_r = v + w * self.L / 2.0

        rpm_l = v_l / (2 * math.pi * self.r) * 60.0
        rpm_r = v_r / (2 * math.pi * self.r) * 60.0

        self.target_rpm_l = max(-self.max_rpm, min(self.max_rpm, rpm_l))
        self.target_rpm_r = max(-self.max_rpm, min(self.max_rpm, rpm_r))
        self.last_cmd_time = self.get_clock().now()

    # ──────────────────────────────────────────────────────────────────
    def control_loop(self):
        dt = 0.02  # 50 Hz

        # ── Watchdog or hardware fault: stop ──────────────────────────
        elapsed = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if self.hardware_fault or (elapsed > self.watchdog_s and not self._is_teleop_active()):
            self.target_rpm_l = 0.0
            self.target_rpm_r = 0.0

        # ── Ramp limiting ─────────────────────────────────────────────
        max_delta = self.ramp * dt
        self.current_rpm_l = self._ramp(self.current_rpm_l, self.target_rpm_l, max_delta)
        self.current_rpm_r = self._ramp(self.current_rpm_r, self.target_rpm_r, max_delta)

        # ── Send to hardware ──────────────────────────────────────────
        if not self.sim_mode and self.serial:
            cmd = f"L{self.current_rpm_l:.1f} R{self.current_rpm_r:.1f}\n"
            self.serial.write(cmd.encode())

        # ── Publish RPM & normalized motor effort ─────────────────────
        self.pub_lrpm.publish(Float32(data=float(self.current_rpm_l)))
        self.pub_rrpm.publish(Float32(data=float(self.current_rpm_r)))
        self.pub_effort.publish(Float64MultiArray(data=[
            float(self.current_rpm_l / max(1.0, self.max_rpm)),
            float(self.current_rpm_r / max(1.0, self.max_rpm)),
        ]))

        # ── Dead-reckoning odometry ───────────────────────────────────
        v_l = self.current_rpm_l * (2 * math.pi * self.r) / 60.0
        v_r = self.current_rpm_r * (2 * math.pi * self.r) / 60.0
        v   = (v_l + v_r) / 2.0
        w   = (v_r - v_l) / self.L

        self.odom_x   += v * math.cos(self.odom_yaw) * dt
        self.odom_y   += v * math.sin(self.odom_yaw) * dt
        self.odom_yaw += w * dt

        self._publish_odometry(v, w)

    # ──────────────────────────────────────────────────────────────────
    def _ramp(self, current: float, target: float, max_delta: float) -> float:
        diff = target - current
        return current + max(-max_delta, min(max_delta, diff))

    # ──────────────────────────────────────────────────────────────────
    def _publish_odometry(self, v: float, w: float):
        now = self.get_clock().now().to_msg()

        odom = Odometry()
        odom.header.stamp    = now
        odom.header.frame_id = "odom"
        odom.child_frame_id  = "base_link"

        odom.pose.pose.position.x = self.odom_x
        odom.pose.pose.position.y = self.odom_y

        # Quaternion from yaw
        cy = math.cos(self.odom_yaw / 2)
        sy = math.sin(self.odom_yaw / 2)
        odom.pose.pose.orientation.w = cy
        odom.pose.pose.orientation.z = sy

        odom.twist.twist.linear.x  = v
        odom.twist.twist.angular.z = w

        self.pub_odom.publish(odom)

        # Broadcast TF: odom → base_link
        if self.tf_broadcaster:
            t = TransformStamped()
            t.header.stamp    = now
            t.header.frame_id = "odom"
            t.child_frame_id  = "base_link"
            t.transform.translation.x = self.odom_x
            t.transform.translation.y = self.odom_y
            t.transform.rotation.w    = cy
            t.transform.rotation.z    = sy
            self.tf_broadcaster.sendTransform(t)

    # ──────────────────────────────────────────────────────────────────
    def _open_serial(self):
        try:
            import serial
            self.serial = serial.Serial(self.port, self.baud, timeout=0.1)
            self.get_logger().info(f"Serial port opened: {self.port}")
        except Exception as e:
            self.get_logger().error(f"Could not open serial port: {e}")
            self.serial = None


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = MotorControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
