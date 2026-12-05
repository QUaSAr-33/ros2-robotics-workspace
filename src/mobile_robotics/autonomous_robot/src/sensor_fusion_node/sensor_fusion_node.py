#!/usr/bin/env python3
"""
sensor_fusion_node.py
=====================
Fuses multiple odometry sources into a single best-estimate pose.

Sources:
  1. Wheel odometry   (/odom)             — fast but drifts over distance
  2. IMU              (/imu/data)         — good for short-term orientation
  3. Visual odometry  (/vo/odom)          — from ORB-SLAM3 or RTAB-Map

Output:
  /fused_odom  (nav_msgs/Odometry)       — sent to SLAM as the robot's odometry

Algorithm:
  Extended Kalman Filter (EKF) over 6-DOF state:
    x = [px, py, yaw, vx, vy, vyaw]

  Prediction step:  use wheel odometry as motion model
  Update step 1:    correct yaw with IMU gyroscope (high rate, ~200 Hz)
  Update step 2:    correct px,py with visual odometry (low rate, ~30 Hz)

Why this matters:
  - Wheel odometry alone drifts badly on smooth floors
  - IMU alone accumulates angular bias over time
  - Vision alone fails in textureless corridors
  - Fused: each sensor patches the others' weaknesses

Parameters:
  use_imu          : bool  = True
  use_visual_odom  : bool  = False   # enable when SLAM provides /vo/odom
  process_noise_q  : float = 0.01
  meas_noise_r_odom: float = 0.1
  meas_noise_r_imu : float = 0.05
  meas_noise_r_vo  : float = 0.2
  publish_rate_hz  : float = 50.0
"""

import rclpy
from rclpy.node import Node
import numpy as np
import math
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Header


# ── Simple EKF for 2D robot state ─────────────────────────────────────────────
class RobotEKF:
    """
    State: [px, py, yaw, vx, vy, vyaw]  (6-DOF in 2D plane)
    """
    def __init__(self, Q: float = 0.01, R_odom: float = 0.1, R_imu: float = 0.05):
        self.x = np.zeros(6)           # state mean
        self.P = np.eye(6) * 0.1       # state covariance

        # Process noise covariance
        self.Q = np.eye(6) * Q

        # Measurement noise
        self.R_odom = np.eye(3) * R_odom  # [vx, vy, vyaw]
        self.R_imu  = np.eye(1) * R_imu   # [vyaw]
        self.R_vo   = np.eye(2) * 0.2     # [px, py]

    def predict(self, dt: float):
        """Propagate state forward in time using constant-velocity model."""
        px, py, yaw, vx, vy, vyaw = self.x

        # Update position from velocity
        self.x[0] = px + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        self.x[1] = py + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        self.x[2] = yaw + vyaw * dt

        # Jacobian of the motion model (F matrix)
        F = np.eye(6)
        F[0, 2] = (-vx * math.sin(yaw) - vy * math.cos(yaw)) * dt
        F[0, 3] =  math.cos(yaw) * dt
        F[0, 4] = -math.sin(yaw) * dt
        F[1, 2] = ( vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        F[1, 3] =  math.sin(yaw) * dt
        F[1, 4] =  math.cos(yaw) * dt
        F[2, 5] =  dt

        # Propagate covariance
        self.P = F @ self.P @ F.T + self.Q

    def update_from_odom(self, vx: float, vy: float, vyaw: float):
        """Update velocity states from wheel odometry."""
        z = np.array([vx, vy, vyaw])
        H = np.zeros((3, 6))
        H[0, 3] = H[1, 4] = H[2, 5] = 1.0  # observe vx, vy, vyaw
        self._ekf_update(z, H, self.R_odom)

    def update_from_imu(self, vyaw: float):
        """Update angular velocity from IMU gyroscope."""
        z = np.array([vyaw])
        H = np.zeros((1, 6))
        H[0, 5] = 1.0  # observe vyaw
        self._ekf_update(z, H, self.R_imu)

    def update_from_vo(self, px: float, py: float):
        """Update position from visual odometry."""
        z = np.array([px, py])
        H = np.zeros((2, 6))
        H[0, 0] = H[1, 1] = 1.0  # observe px, py
        self._ekf_update(z, H, self.R_vo)

    def _ekf_update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray):
        """Standard EKF measurement update."""
        y  = z - H @ self.x                          # innovation
        S  = H @ self.P @ H.T + R                    # innovation covariance
        K  = self.P @ H.T @ np.linalg.inv(S)         # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P

    @property
    def pose(self):
        return self.x[0], self.x[1], self.x[2]  # px, py, yaw

    @property
    def velocity(self):
        return self.x[3], self.x[4], self.x[5]  # vx, vy, vyaw


# ── Sensor Fusion Node ────────────────────────────────────────────────────────
class SensorFusionNode(Node):

    def __init__(self):
        super().__init__("sensor_fusion_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("use_imu",           True)
        self.declare_parameter("use_visual_odom",   False)
        self.declare_parameter("process_noise_q",   0.01)
        self.declare_parameter("meas_noise_r_odom", 0.1)
        self.declare_parameter("meas_noise_r_imu",  0.05)
        self.declare_parameter("publish_rate_hz",   50.0)

        p          = lambda n: self.get_parameter(n).value
        use_imu    = p("use_imu")
        use_vo     = p("use_visual_odom")
        pub_rate   = p("publish_rate_hz")

        # ── EKF ──────────────────────────────────────────────────────────
        self.ekf = RobotEKF(
            Q=p("process_noise_q"),
            R_odom=p("meas_noise_r_odom"),
            R_imu=p("meas_noise_r_imu"),
        )

        self._last_time = self.get_clock().now()

        # ── Subscribers ──────────────────────────────────────────────────
        self.sub_odom = self.create_subscription(
            Odometry, "/odom", self._odom_cb, 50
        )
        if use_imu:
            self.sub_imu = self.create_subscription(
                Imu, "/imu/data", self._imu_cb, 100
            )
        if use_vo:
            self.sub_vo = self.create_subscription(
                Odometry, "/vo/odom", self._vo_cb, 30
            )

        # ── Publishers ───────────────────────────────────────────────────
        self.pub_fused = self.create_publisher(Odometry, "/fused_odom", 50)

        # TF broadcaster
        try:
            from tf2_ros import TransformBroadcaster
            self.tf_pub = TransformBroadcaster(self)
        except ImportError:
            self.tf_pub = None

        # ── Timer (predict + publish at fixed rate) ───────────────────────
        self.timer = self.create_timer(1.0 / pub_rate, self._publish_fused)

        self.get_logger().info(
            f"Sensor fusion node ready | IMU={'on' if use_imu else 'off'} "
            f"| VisualOdom={'on' if use_vo else 'off'}"
        )

    # ──────────────────────────────────────────────────────────────────
    def _odom_cb(self, msg: Odometry):
        """Wheel odometry callback — update EKF velocity states."""
        vx   = msg.twist.twist.linear.x
        vy   = msg.twist.twist.linear.y
        vyaw = msg.twist.twist.angular.z
        self.ekf.update_from_odom(vx, vy, vyaw)

    def _imu_cb(self, msg: Imu):
        """IMU callback — update angular velocity from gyro z-axis."""
        vyaw = msg.angular_velocity.z
        self.ekf.update_from_imu(vyaw)

    def _vo_cb(self, msg: Odometry):
        """Visual odometry callback — update position states."""
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        self.ekf.update_from_vo(px, py)

    # ──────────────────────────────────────────────────────────────────
    def _publish_fused(self):
        now = self.get_clock().now()
        dt  = (now - self._last_time).nanoseconds / 1e9
        dt  = min(max(dt, 1e-4), 0.1)   # clamp to sane range
        self._last_time = now

        # Predict forward
        self.ekf.predict(dt)

        px, py, yaw  = self.ekf.pose
        vx, vy, vyaw = self.ekf.velocity

        # ── Odometry message ──────────────────────────────────────────
        odom = Odometry()
        odom.header.stamp    = now.to_msg()
        odom.header.frame_id = "odom"
        odom.child_frame_id  = "base_link"

        odom.pose.pose.position.x = px
        odom.pose.pose.position.y = py

        cy = math.cos(yaw / 2)
        sy = math.sin(yaw / 2)
        odom.pose.pose.orientation.w = cy
        odom.pose.pose.orientation.z = sy

        # Covariance (diagonal from EKF P matrix)
        P = self.ekf.P
        cov = [0.0] * 36
        cov[0]  = float(P[0, 0])  # px var
        cov[7]  = float(P[1, 1])  # py var
        cov[35] = float(P[2, 2])  # yaw var
        odom.pose.covariance = cov

        odom.twist.twist.linear.x  = vx
        odom.twist.twist.angular.z = vyaw

        self.pub_fused.publish(odom)

        # ── TF ────────────────────────────────────────────────────────
        if self.tf_pub:
            t = TransformStamped()
            t.header.stamp    = odom.header.stamp
            t.header.frame_id = "odom"
            t.child_frame_id  = "base_link"
            t.transform.translation.x = px
            t.transform.translation.y = py
            t.transform.rotation.w    = cy
            t.transform.rotation.z    = sy
            self.tf_pub.sendTransform(t)


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = SensorFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
