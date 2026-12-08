import json
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    serial = None
    HAS_SERIAL = False


class ArduinoNode(Node):
    """Bridges pan/tilt stepper commands to Arduino serial or simulated turret state."""

    def __init__(self):
        super().__init__('arduino_node')

        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('serial_enabled', True)

        port = self.get_parameter('port').get_parameter_value().string_value
        baud = self.get_parameter('baudrate').get_parameter_value().integer_value
        serial_enabled = bool(self.get_parameter('serial_enabled').value)

        self.ser = None
        if serial_enabled and HAS_SERIAL:
            try:
                self.ser = serial.Serial(port, baud, timeout=1)
                self.get_logger().info(f'Connected to Arduino on {port}')
            except Exception as exc:
                self.get_logger().warn(f'Serial port {port} unavailable ({exc}); running simulated turret bridge.')

        self.sub_pan = self.create_subscription(Int32, '/cmd_pan', self.pan_callback, 10)
        self.sub_tilt = self.create_subscription(Int32, '/cmd_tilt', self.tilt_callback, 10)

        self.pub_tx = self.create_publisher(String, '/turret/serial_tx', 10)
        self.pub_state = self.create_publisher(String, '/turret/state', 10)

        self.pan_cmd = 0
        self.tilt_cmd = 0
        self.pan_deg = 90.0
        self.tilt_deg = 90.0

        self.timer = self.create_timer(0.05, self.send_command)

    def pan_callback(self, msg: Int32):
        self.pan_cmd = int(msg.data)

    def tilt_callback(self, msg: Int32):
        self.tilt_cmd = int(msg.data)

    def send_command(self):
        cmd = f'P:{self.pan_cmd},T:{self.tilt_cmd}'
        if self.ser is not None and self.ser.is_open:
            try:
                self.ser.write((cmd + '\n').encode('ascii'))
            except Exception:
                self.get_logger().warn('Serial write failed; continuing in simulated state.')
                self.ser = None

        self.pan_deg = max(0.0, min(180.0, self.pan_deg + self.pan_cmd * 0.08))
        self.tilt_deg = max(20.0, min(160.0, self.tilt_deg + self.tilt_cmd * 0.08))

        self.pub_tx.publish(String(data=cmd))
        self.pub_state.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'pan_cmd': self.pan_cmd,
            'tilt_cmd': self.tilt_cmd,
            'pan_deg': round(self.pan_deg, 2),
            'tilt_deg': round(self.tilt_deg, 2),
            'hardware_connected': self.ser is not None,
        })))

    def destroy_node(self):
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArduinoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
