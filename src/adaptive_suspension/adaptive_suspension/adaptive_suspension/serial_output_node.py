"""
adaptive_suspension/serial_output_node.py

Node: serial_output_node
─────────────────────────
Subscribes to all control/sensor data and serializes it to:
  1. A physical serial port (e.g. /dev/ttyUSB0) for your damper hardware.
  2. A fallback CSV file if serial is unavailable.

Output packet (CSV, default 50 Hz):
  timestamp, damping, speed_mps, bump_count, bump_severity,
  bump_distance_m, pid_output, road_roughness

Subscribes:
  /suspension/control/damping    (std_msgs/Float32)
  /suspension/control/pid_debug  (std_msgs/String — JSON)
  /suspension/vehicle/speed_mps  (std_msgs/Float32)
  /suspension/road/bumps         (std_msgs/String — JSON)
  /suspension/road/roughness     (std_msgs/Float32)

Publishes:
  /suspension/output/serial_packet (std_msgs/String) — for monitoring
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String
import json
import time
import csv
import os
import threading

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

from .topics import (
    TOPIC_DAMPING_CMD, TOPIC_PID_DEBUG,
    TOPIC_VEHICLE_SPEED, TOPIC_BUMP_EVENTS,
    TOPIC_ROAD_ROUGHNESS, TOPIC_SERIAL_PACKET
)


class SerialOutputNode(Node):
    def __init__(self):
        super().__init__('serial_output_node')

        # ── Parameters ───────────────────────────────────────────────────────
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baud_rate', 115200)
        self.declare_parameter('output_format', 'csv')
        self.declare_parameter('publish_hz', 50)
        self.declare_parameter('fallback_to_file', True)
        self.declare_parameter('fallback_file', '/tmp/suspension_output.csv')
        self.declare_parameter('csv_columns', [
            'timestamp', 'damping', 'speed_mps', 'bump_count',
            'bump_severity', 'bump_distance_m', 'pid_output', 'road_roughness'
        ])

        self.port         = self.get_parameter('port').value
        self.baud         = self.get_parameter('baud_rate').value
        self.fmt          = self.get_parameter('output_format').value
        self.publish_hz   = self.get_parameter('publish_hz').value
        self.fallback     = self.get_parameter('fallback_to_file').value
        self.fallback_file = self.get_parameter('fallback_file').value
        self.csv_cols     = self.get_parameter('csv_columns').value

        # ── State (thread-safe) ────────────────────────────────────────────
        self._lock = threading.Lock()
        self._damping      = 1500.0
        self._speed_mps    = 0.0
        self._bump_count   = 0
        self._bump_severity = 0
        self._bump_dist_m  = 0.0
        self._pid_output   = 0.0
        self._roughness    = 0.0

        # ── Serial port ───────────────────────────────────────────────────────
        self._serial = None
        self._csv_writer = None
        self._csv_file = None

        if SERIAL_AVAILABLE:
            self._open_serial()
        else:
            self.get_logger().warn(
                'pyserial not installed (pip install pyserial). '
                'Serial output disabled.')

        if self._serial is None and self.fallback:
            self._open_csv_fallback()

        # ── Subscriptions ────────────────────────────────────────────────────
        self.sub_damping   = self.create_subscription(
            Float32, TOPIC_DAMPING_CMD,   self._cb_damping,   10)
        self.sub_pid_debug = self.create_subscription(
            String,  TOPIC_PID_DEBUG,     self._cb_pid,        10)
        self.sub_speed     = self.create_subscription(
            Float32, TOPIC_VEHICLE_SPEED, self._cb_speed,      10)
        self.sub_bumps     = self.create_subscription(
            String,  TOPIC_BUMP_EVENTS,   self._cb_bumps,      10)
        self.sub_roughness = self.create_subscription(
            Float32, TOPIC_ROAD_ROUGHNESS, self._cb_roughness, 10)

        # ── Publisher (for ROS monitoring) ───────────────────────────────────
        self.pub_packet = self.create_publisher(String, TOPIC_SERIAL_PACKET, 10)

        # ── Output timer ─────────────────────────────────────────────────────
        self.output_timer = self.create_timer(
            1.0 / self.publish_hz, self._output_tick)

        self.get_logger().info(
            f'serial_output_node ready | port={self.port} baud={self.baud} '
            f'format={self.fmt} @ {self.publish_hz}Hz')

    # ── Serial / file setup ────────────────────────────────────────────────

    def _open_serial(self):
        try:
            self._serial = serial.Serial(
                self.port, self.baud, timeout=0.1)
            self.get_logger().info(
                f'Serial port opened: {self.port} @ {self.baud}bps')
        except Exception as e:
            self.get_logger().warn(
                f'Could not open serial port {self.port}: {e}. '
                f'Falling back to file if enabled.')
            self._serial = None

    def _open_csv_fallback(self):
        try:
            exists = os.path.exists(self.fallback_file)
            self._csv_file = open(self.fallback_file, 'a', newline='')
            self._csv_writer = csv.writer(self._csv_file)
            if not exists:
                self._csv_writer.writerow(self.csv_cols)
                self._csv_file.flush()
            self.get_logger().info(
                f'CSV fallback output: {self.fallback_file}')
        except Exception as e:
            self.get_logger().error(f'Cannot open fallback CSV: {e}')

    # ── Subscriber callbacks ───────────────────────────────────────────────

    def _cb_damping(self, msg: Float32):
        with self._lock:
            self._damping = float(msg.data)

    def _cb_speed(self, msg: Float32):
        with self._lock:
            self._speed_mps = float(msg.data)

    def _cb_roughness(self, msg: Float32):
        with self._lock:
            self._roughness = float(msg.data)

    def _cb_bumps(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        bumps = data.get('bumps', [])
        with self._lock:
            self._bump_count = len(bumps)
            if bumps:
                max_bump = max(bumps, key=lambda b: b.get('severity', 0))
                self._bump_severity = max_bump.get('severity', 0)
                self._bump_dist_m   = max_bump.get('distance_m', 0.0)
            else:
                self._bump_severity = 0
                self._bump_dist_m   = 0.0

    def _cb_pid(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self._lock:
            self._pid_output = data.get('output', 0.0)

    # ── Output tick ───────────────────────────────────────────────────────────

    def _output_tick(self):
        with self._lock:
            row_data = {
                'timestamp':       round(time.time(), 4),
                'damping':         round(self._damping, 2),
                'speed_mps':       round(self._speed_mps, 4),
                'bump_count':      self._bump_count,
                'bump_severity':   self._bump_severity,
                'bump_distance_m': round(self._bump_dist_m, 4),
                'pid_output':      round(self._pid_output, 2),
                'road_roughness':  round(self._roughness, 4),
            }

        packet = self._serialize(row_data)

        # Write to serial
        if self._serial and self._serial.is_open:
            try:
                self._serial.write((packet + '\n').encode('utf-8'))
            except Exception as e:
                self.get_logger().warn(f'Serial write error: {e}')

        # Write to CSV fallback
        if self._csv_writer is not None:
            try:
                row_vals = [row_data.get(c, '') for c in self.csv_cols]
                self._csv_writer.writerow(row_vals)
                if int(time.time() * 10) % 50 == 0:  # flush every ~5 sec
                    self._csv_file.flush()
            except Exception as e:
                self.get_logger().warn(f'CSV write error: {e}')

        # Publish to ROS topic for monitoring
        self.pub_packet.publish(String(data=packet))

    def _serialize(self, data: dict) -> str:
        if self.fmt == 'json':
            return json.dumps(data)
        elif self.fmt == 'binary':
            # Simple binary: 8 floats = 64 bytes
            import struct
            vals = [
                data['timestamp'], data['damping'], data['speed_mps'],
                float(data['bump_count']), float(data['bump_severity']),
                data['bump_distance_m'], data['pid_output'], data['road_roughness']
            ]
            return struct.pack('8f', *vals).hex()
        else:  # csv (default)
            return ','.join(str(data.get(c, '')) for c in self.csv_cols)

    def destroy_node(self):
        if self._serial and self._serial.is_open:
            self._serial.close()
        if self._csv_file:
            self._csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SerialOutputNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
