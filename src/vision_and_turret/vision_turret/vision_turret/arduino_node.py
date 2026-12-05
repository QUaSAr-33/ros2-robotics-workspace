import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
import serial


class ArduinoNode(Node):

    def __init__(self):
        super().__init__('arduino_node')

        # Serial setup
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)

        port = self.get_parameter('port').get_parameter_value().string_value
        baud = self.get_parameter('baudrate').get_parameter_value().integer_value

        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.get_logger().info(f"Connected to Arduino on {port}")
        except:
            self.get_logger().error("Failed to connect to Arduino")
            self.ser = None

        # Subscribers
        self.sub_pan = self.create_subscription(
            Int32,
            '/cmd_pan',
            self.pan_callback,
            10
        )

        self.sub_tilt = self.create_subscription(
            Int32,
            '/cmd_tilt',
            self.tilt_callback,
            10
        )

        # Internal state
        self.pan_cmd = 0
        self.tilt_cmd = 0

        # Timer for sending data
        self.timer = self.create_timer(0.05, self.send_command)  # 20 Hz

    def pan_callback(self, msg):
        self.pan_cmd = msg.data

    def tilt_callback(self, msg):
        self.tilt_cmd = msg.data

    def send_command(self):
        if self.ser is None:
            return

        cmd = f"P:{self.pan_cmd},T:{self.tilt_cmd}\n"

        try:
            self.ser.write(cmd.encode())
            self.get_logger().info(f"Command sent: {cmd.strip()}")
        except:
            self.get_logger().warn("Serial write failed")


def main(args=None):
    rclpy.init(args=args)
    node = ArduinoNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
    