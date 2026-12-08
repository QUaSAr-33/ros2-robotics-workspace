import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from std_msgs.msg import Int32, Bool
import time


class XControlNode(Node):

    def __init__(self):
        super().__init__('x_stepper_node')

        self.sub_pos = self.create_subscription(
            Point,
            '/hand/position',
            self.pos_callback,
            10
        )

        self.sub_detect = self.create_subscription(
            Bool,
            '/hand/detected',
            self.detect_callback,
            10
        )

        self.pub_cmd = self.create_publisher(Int32, '/cmd_pan', 10)

        # Image parameters
        self.img_width = 320
        self.center_x = self.img_width / 2

        # PID gains (start simple)
        self.Kp = 0.05
        self.Ki = 0.0
        self.Kd = 0.01

        # PID state
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.time()

        self.hand_detected = False

        self.get_logger().info("X Control Node Started")

    def detect_callback(self, msg):
        self.hand_detected = msg.data

    def pos_callback(self, msg):

        if not self.hand_detected:
            return

        current_time = time.time()
        dt = current_time - self.prev_time

        if dt == 0:
            return

        x_hand = msg.x

        # Error
        error = self.center_x - x_hand

        # PID terms
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt

        # PID output
        output = (
            self.Kp * error +
            self.Ki * self.integral +
            self.Kd * derivative
        )

        # Convert to integer command
        cmd = int(output)

        # Dead zone (avoid jitter)
        if abs(error) < 10:
            cmd = 0

        # Limit command
        cmd = max(min(cmd, 50), -50)
        self.get_logger().debug(f'pan cmd={cmd}')

        # Publish
        self.pub_cmd.publish(Int32(data=cmd))

        # Update state
        self.prev_error = error
        self.prev_time = current_time
def main(args=None):
    rclpy.init(args=args)
    node = XControlNode()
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