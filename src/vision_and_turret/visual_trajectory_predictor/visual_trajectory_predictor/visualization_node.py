import json
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class VisualizationNode(Node):
    """Overlays tracked state and future predicted trajectory onto live camera frames."""

    def __init__(self):
        super().__init__('visualization_node')
        self.declare_parameter('gui', False)
        self.gui = bool(self.get_parameter('gui').value)
        self.bridge = CvBridge()

        self.latest_frame = None
        self.latest_state = {}
        self.latest_path = []

        self.img_sub = self.create_subscription(Image, '/camera/image_raw', self.img_cb, 10)
        self.state_sub = self.create_subscription(String, '/object/state_json', self.state_cb, 10)
        self.path_sub = self.create_subscription(Path, '/object/predicted_path', self.path_cb, 10)
        self.vis_pub = self.create_publisher(Image, '/visual_trajectory_predictor/visualization', 10)

        self.timer = self.create_timer(0.05, self.render)
        self.get_logger().info(f'Visual Trajectory Predictor visualization_node started (gui={self.gui}).')

    def img_cb(self, msg: Image):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def state_cb(self, msg: String):
        try:
            self.latest_state = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def path_cb(self, msg: Path):
        self.latest_path = [(int(p.pose.position.x), int(p.pose.position.y)) for p in msg.poses]

    def render(self):
        if self.latest_frame is None:
            return
        vis = self.latest_frame.copy()

        if len(self.latest_path) >= 2:
            for idx in range(len(self.latest_path) - 1):
                cv2.line(vis, self.latest_path[idx], self.latest_path[idx + 1], (0, 255, 255), 2)
                cv2.circle(vis, self.latest_path[idx + 1], 3, (0, 200, 255), -1)

        if 'x' in self.latest_state:
            cx, cy = int(self.latest_state['x']), int(self.latest_state['y'])
            vx, vy = float(self.latest_state['vx']), float(self.latest_state['vy'])
            cv2.circle(vis, (cx, cy), 8, (0, 255, 0), 2)
            cv2.arrowedLine(vis, (cx, cy), (int(cx + 0.2 * vx), int(cy + 0.2 * vy)), (255, 180, 0), 2)
            cv2.putText(
                vis,
                f"ID:{self.latest_state.get('track_id', 1)} v=({vx:.0f},{vy:.0f})",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

        out = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        out.header.stamp = self.get_clock().now().to_msg()
        self.vis_pub.publish(out)

        if self.gui:
            try:
                cv2.imshow('Visual Trajectory Predictor', vis)
                cv2.waitKey(1)
            except Exception:
                self.gui = False

    def destroy_node(self):
        if self.gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
