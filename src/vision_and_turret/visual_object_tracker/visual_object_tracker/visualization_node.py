import json
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


class VisualizationNode(Node):
    """Composes annotated HUD visualization for the vision pipeline."""

    def __init__(self):
        super().__init__('visualization_node')
        self.declare_parameter('gui', False)
        self.gui = bool(self.get_parameter('gui').value)
        self.bridge = CvBridge()

        self.latest_frame = None
        self.latest_edges = None
        self.latest_tracks = []

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.img_sub = self.create_subscription(Image, '/camera/image_raw', self.img_cb, qos)
        self.edge_sub = self.create_subscription(Image, '/camera/edges', self.edge_cb, qos)
        self.trk_sub = self.create_subscription(String, '/vision/tracks_json', self.trk_cb, 10)
        self.out_pub = self.create_publisher(Image, '/vision/pipeline_output', 10)

        self.timer = self.create_timer(0.05, self.render)
        self.get_logger().info(f'Advanced Vision VisualizationNode started (gui={self.gui}).')

    def img_cb(self, msg: Image):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def edge_cb(self, msg: Image):
        try:
            self.latest_edges = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        except Exception:
            pass

    def trk_cb(self, msg: String):
        try:
            self.latest_tracks = json.loads(msg.data).get('tracks', [])
        except json.JSONDecodeError:
            pass

    def render(self):
        if self.latest_frame is None:
            return
        vis = self.latest_frame.copy()
        for t in self.latest_tracks:
            cx, cy = int(t['cx']), int(t['cy'])
            cv2.circle(vis, (cx, cy), 8, (0, 255, 0), 2)
            vx, vy = int(cx + 0.15 * t['vx']), int(cy + 0.15 * t['vy'])
            cv2.arrowedLine(vis, (cx, cy), (vx, vy), (0, 255, 255), 2)
            cv2.putText(
                vis,
                f"{t['label']}#{t['id']}",
                (max(5, cx - 35), max(18, cy - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        cv2.putText(vis, f'Tracks: {len(self.latest_tracks)}', (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

        if self.latest_edges is not None:
            pip = cv2.resize(cv2.cvtColor(self.latest_edges, cv2.COLOR_GRAY2BGR), (160, 120))
            vis[10:130, vis.shape[1] - 170:vis.shape[1] - 10] = pip

        msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        self.out_pub.publish(msg)

        if self.gui:
            try:
                cv2.imshow('Visual Object Tracker', vis)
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


if __name__ == '__main__':
    main()
