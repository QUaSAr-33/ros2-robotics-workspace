import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from ball_balancer_msgs.msg import BallState


class BallStateEstimatorNode(Node):
    """Estimates smooth ball position and velocity via an alpha-beta observer."""

    def __init__(self):
        super().__init__('ball_balancer_estimator')

        self.declare_parameter('alpha', 0.65)
        self.declare_parameter('beta', 0.25)

        self.alpha = float(self.get_parameter('alpha').value)
        self.beta = float(self.get_parameter('beta').value)

        self.initialized = False
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.last_time = None

        self.sub = self.create_subscription(PointStamped, '/ball_position', self.pos_callback, 10)
        self.pub = self.create_publisher(BallState, '/ball_state', 10)
        self.get_logger().info('BallStateEstimatorNode started.')

    def pos_callback(self, msg: PointStamped):
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = stamp_s if stamp_s > 0 else time.monotonic()

        meas_x = float(msg.point.x)
        meas_y = float(msg.point.y)

        if not self.initialized:
            self.x = meas_x
            self.y = meas_y
            self.vx = 0.0
            self.vy = 0.0
            self.last_time = now
            self.initialized = True
        else:
            dt = max(1e-3, min(0.25, now - self.last_time))
            self.last_time = now

            pred_x = self.x + self.vx * dt
            pred_y = self.y + self.vy * dt
            rx = meas_x - pred_x
            ry = meas_y - pred_y

            self.x = pred_x + self.alpha * rx
            self.y = pred_y + self.alpha * ry
            self.vx = max(-2.0, min(2.0, self.vx + (self.beta / dt) * rx))
            self.vy = max(-2.0, min(2.0, self.vy + (self.beta / dt) * ry))

        out = BallState()
        out.x = float(self.x)
        out.y = float(self.y)
        out.vx = float(self.vx)
        out.vy = float(self.vy)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = BallStateEstimatorNode()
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
