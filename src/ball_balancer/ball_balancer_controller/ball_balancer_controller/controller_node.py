import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState
from ball_balancer_msgs.msg import BallState, PlateCommand


class BallPlateControllerNode(Node):
    """2D decoupled PID + derivative-on-measurement controller for ball-and-plate."""

    def __init__(self):
        super().__init__('ball_balancer_controller')

        self.declare_parameter('kp', 1.6)
        self.declare_parameter('ki', 0.25)
        self.declare_parameter('kd', 0.90)
        self.declare_parameter('max_tilt_rad', 0.25)
        self.declare_parameter('integral_limit', 0.15)
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)

        self.kp = float(self.get_parameter('kp').value)
        self.ki = float(self.get_parameter('ki').value)
        self.kd = float(self.get_parameter('kd').value)
        self.max_tilt = float(self.get_parameter('max_tilt_rad').value)
        self.int_limit = float(self.get_parameter('integral_limit').value)
        self.target_x = float(self.get_parameter('target_x').value)
        self.target_y = float(self.get_parameter('target_y').value)

        self.int_x = 0.0
        self.int_y = 0.0
        self.last_t = time.monotonic()

        self.sub_state = self.create_subscription(BallState, '/ball_state', self.state_callback, 10)
        self.sub_target = self.create_subscription(PointStamped, '/ball_target', self.target_callback, 10)

        self.pub_cmd = self.create_publisher(PlateCommand, '/plate_command', 10)
        self.pub_js = self.create_publisher(JointState, '/joint_states', 10)

        self.get_logger().info('BallPlateControllerNode started.')

    def target_callback(self, msg: PointStamped):
        self.target_x = max(-0.10, min(0.10, float(msg.point.x)))
        self.target_y = max(-0.10, min(0.10, float(msg.point.y)))

    def state_callback(self, msg: BallState):
        now = time.monotonic()
        dt = max(1e-3, min(0.2, now - self.last_t))
        self.last_t = now

        err_x = self.target_x - float(msg.x)
        err_y = self.target_y - float(msg.y)

        self.int_x = max(-self.int_limit, min(self.int_limit, self.int_x + err_x * dt))
        self.int_y = max(-self.int_limit, min(self.int_limit, self.int_y + err_y * dt))

        pitch_cmd = self.kp * err_x + self.ki * self.int_x - self.kd * float(msg.vx)
        roll_cmd = self.kp * err_y + self.ki * self.int_y - self.kd * float(msg.vy)

        pitch_cmd = max(-self.max_tilt, min(self.max_tilt, pitch_cmd))
        roll_cmd = max(-self.max_tilt, min(self.max_tilt, roll_cmd))

        cmd = PlateCommand()
        cmd.roll = float(roll_cmd)
        cmd.pitch = float(pitch_cmd)
        self.pub_cmd.publish(cmd)

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ['roll_joint', 'pitch_joint', 'ball_x_joint', 'ball_y_joint']
        js.position = [
            float(-roll_cmd),
            float(pitch_cmd),
            float(max(-0.14, min(0.14, msg.x))),
            float(max(-0.14, min(0.14, msg.y))),
        ]
        self.pub_js.publish(js)


def main(args=None):
    rclpy.init(args=args)
    node = BallPlateControllerNode()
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
