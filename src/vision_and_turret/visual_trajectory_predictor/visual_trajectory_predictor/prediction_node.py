import json
import time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String


class PredictionNode(Node):
    """Rolls forward constant-acceleration motion model to predict future object trajectory."""

    def __init__(self):
        super().__init__('prediction_node')
        self.declare_parameter('horizon_steps', 15)
        self.declare_parameter('step_dt', 0.05)
        self.declare_parameter('image_width', 640.0)
        self.declare_parameter('image_height', 480.0)

        self.steps = int(self.get_parameter('horizon_steps').value)
        self.dt = float(self.get_parameter('step_dt').value)
        self.w = float(self.get_parameter('image_width').value)
        self.h = float(self.get_parameter('image_height').value)

        self.sub = self.create_subscription(Float32MultiArray, '/object/state', self.state_callback, 10)
        self.path_pub = self.create_publisher(Path, '/object/predicted_path', 10)
        self.json_pub = self.create_publisher(String, '/object/prediction_json', 10)
        self.get_logger().info('Motion Prediction prediction_node started.')

    def state_callback(self, msg: Float32MultiArray):
        if len(msg.data) < 6:
            return
        x, y, vx, vy, ax, ay = [float(v) for v in msg.data[:6]]

        now_stamp = self.get_clock().now().to_msg()
        path_msg = Path()
        path_msg.header.stamp = now_stamp
        path_msg.header.frame_id = 'camera_frame'

        points_json = []
        px, py, pvx, pvy = x, y, vx, vy
        for k in range(1, self.steps + 1):
            px += pvx * self.dt + 0.5 * ax * self.dt * self.dt
            py += pvy * self.dt + 0.5 * ay * self.dt * self.dt
            pvx += ax * self.dt
            pvy += ay * self.dt

            if px < 0.0 or px > self.w:
                px = max(0.0, min(self.w, px))
                pvx *= -0.8
            if py < 0.0 or py > self.h:
                py = max(0.0, min(self.h, py))
                pvy *= -0.8

            pose = PoseStamped()
            pose.header.stamp = now_stamp
            pose.header.frame_id = 'camera_frame'
            pose.pose.position.x = float(px)
            pose.pose.position.y = float(py)
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
            points_json.append({'t_offset_s': round(k * self.dt, 2), 'x': round(px, 1), 'y': round(py, 1)})

        self.path_pub.publish(path_msg)
        self.json_pub.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'horizon_s': round(self.steps * self.dt, 2),
            'predicted_points': points_json,
        })))


def main(args=None):
    rclpy.init(args=args)
    node = PredictionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
