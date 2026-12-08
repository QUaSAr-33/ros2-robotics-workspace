import json
import math
import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ball_balancer_msgs.msg import BallState, PlateCommand

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    serial = None
    HAS_SERIAL = False


class BallPlateHardwareNode(Node):
    """Simulates rolling ball physics + synthetic overhead camera and serial bridge."""

    def __init__(self):
        super().__init__('ball_balancer_hardware')

        self.declare_parameter('simulation_mode', True)
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('rate_hz', 30.0)
        self.declare_parameter('plate_width_m', 0.30)
        self.declare_parameter('plate_height_m', 0.30)
        self.declare_parameter('image_size', 480)
        self.declare_parameter('init_x', 0.08)
        self.declare_parameter('init_y', -0.06)
        self.declare_parameter('serial_enabled', False)
        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)

        self.sim_mode = bool(self.get_parameter('simulation_mode').value)
        self.camera_index = int(self.get_parameter('camera_index').value)
        self.rate_hz = max(5.0, float(self.get_parameter('rate_hz').value))
        self.plate_w = float(self.get_parameter('plate_width_m').value)
        self.plate_h = float(self.get_parameter('plate_height_m').value)
        self.img_size = int(self.get_parameter('image_size').value)
        self.serial_enabled = bool(self.get_parameter('serial_enabled').value)
        self.serial_port = str(self.get_parameter('serial_port').value)
        self.baudrate = int(self.get_parameter('baudrate').value)

        self.x = float(self.get_parameter('init_x').value)
        self.y = float(self.get_parameter('init_y').value)
        self.vx = 0.0
        self.vy = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.last_t = time.monotonic()
        self.last_tx = ''
        self.frame_count = 0

        self.cap = None
        self.camera_source = 'synthetic_physics'
        if not self.sim_mode:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            if cap.isOpened():
                self.cap = cap
                self.camera_source = f'/dev/video{self.camera_index}'
                self.get_logger().info(f'Hardware overhead camera opened: {self.camera_source}')
            else:
                cap.release()
                self.get_logger().warn(
                    f'Hardware camera /dev/video{self.camera_index} unavailable; falling back to synthetic test frame.'
                )
                self.camera_source = 'hardware_fallback_blank'

        self.ser = None
        if self.serial_enabled and HAS_SERIAL:
            try:
                self.ser = serial.Serial(self.serial_port, self.baudrate, timeout=0.05)
                self.get_logger().info(f'Connected to plate servos on {self.serial_port}')
            except Exception as exc:
                self.get_logger().warn(f'Serial {self.serial_port} unavailable ({exc}); running dry-run.')

        self.bridge = CvBridge()
        self.sub_cmd = self.create_subscription(PlateCommand, '/plate_command', self.cmd_callback, 10)
        self.pub_img = self.create_publisher(Image, '/image_raw', 10)
        self.pub_gt = self.create_publisher(BallState, '/ball_plate/ground_truth', 10)
        self.pub_serial = self.create_publisher(String, '/ball_plate/serial_tx', 10)
        self.pub_hw_status = self.create_publisher(String, '/ball_plate/hardware_status', 10)

        self.timer = self.create_timer(1.0 / self.rate_hz, self.step_tick)
        self.get_logger().info(
            f'BallPlateHardwareNode started (simulation_mode={self.sim_mode}, cam={self.camera_source}).'
        )

    def cmd_callback(self, msg: PlateCommand):
        self.roll = max(-0.30, min(0.30, float(msg.roll)))
        self.pitch = max(-0.30, min(0.30, float(msg.pitch)))

        packet = f'R:{math.degrees(self.roll):+.2f},P:{math.degrees(self.pitch):+.2f}'
        self.last_tx = packet
        if self.ser is not None and self.ser.is_open:
            try:
                self.ser.write((packet + '\n').encode('ascii'))
            except Exception:
                self.ser = None
        self.pub_serial.publish(String(data=packet))

    def step_tick(self):
        now = time.monotonic()
        dt = max(1e-3, min(0.1, now - self.last_t))
        self.last_t = now
        frame = None

        if self.sim_mode:
            g_eff = (5.0 / 7.0) * 9.81
            damping = 0.35
            ax = g_eff * math.sin(self.pitch) - damping * self.vx
            ay = g_eff * math.sin(self.roll) - damping * self.vy

            self.vx += ax * dt
            self.vy += ay * dt
            self.x += self.vx * dt
            self.y += self.vy * dt

            half_x = self.plate_w * 0.5 - 0.015
            half_y = self.plate_h * 0.5 - 0.015
            if abs(self.x) > half_x:
                self.x = math.copysign(half_x, self.x)
                self.vx *= -0.4
            if abs(self.y) > half_y:
                self.y = math.copysign(half_y, self.y)
                self.vy *= -0.4

            gt = BallState()
            gt.x = float(self.x)
            gt.y = float(self.y)
            gt.vx = float(self.vx)
            gt.vy = float(self.vy)
            self.pub_gt.publish(gt)
            frame = self._render_plate_image()
        else:
            if self.cap is not None and self.cap.isOpened():
                ret, cam_frame = self.cap.read()
                if ret and cam_frame is not None:
                    frame = cv2.resize(cam_frame, (self.img_size, self.img_size))
            if frame is None:
                frame = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        self.frame_count += 1
        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = 'camera_link'
        self.pub_img.publish(img_msg)

        if self.frame_count % 10 == 0:
            self.pub_hw_status.publish(String(data=json.dumps({
                'simulation_mode': self.sim_mode,
                'camera_source': self.camera_source,
                'serial_enabled': self.serial_enabled,
                'serial_connected': bool(self.ser is not None and self.ser.is_open),
                'serial_port': self.serial_port,
                'frames_published': self.frame_count,
                'last_tx': self.last_tx,
            })))

    def _render_plate_image(self):
        s = self.img_size
        frame = np.full((s, s, 3), 38, dtype=np.uint8)
        for step in range(0, s, s // 6):
            cv2.line(frame, (step, 0), (step, s), (60, 60, 70), 1)
            cv2.line(frame, (0, step), (s, step), (60, 60, 70), 1)
        cv2.drawMarker(frame, (s // 2, s // 2), (200, 200, 200), cv2.MARKER_CROSS, 18, 1)

        cx = int(np.clip((self.x / self.plate_w + 0.5) * s, 16, s - 16))
        cy = int(np.clip((self.y / self.plate_h + 0.5) * s, 16, s - 16))
        # Red ball in BGR (HSV H=0..10, high S & V) for ball_balancer_detector
        cv2.circle(frame, (cx, cy), 18, (15, 15, 240), -1)
        cv2.circle(frame, (cx - 5, cy - 5), 5, (80, 80, 255), -1)
        return frame

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BallPlateHardwareNode()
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
