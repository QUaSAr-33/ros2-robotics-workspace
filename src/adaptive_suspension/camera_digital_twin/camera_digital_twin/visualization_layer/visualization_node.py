import json
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


class VisualizationNode(Node):
    """Composes HUD overlay combining stabilized road feed, tracked hazards, and decision state."""

    def __init__(self):
        super().__init__('visualization_node')

        self.declare_parameter('gui', False)
        self.gui = bool(self.get_parameter('gui').value)

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.bridge = CvBridge()
        self.latest_frame = None
        self.latest_seg = None
        self.latest_flow = None
        self.latest_tracks = []
        self.latest_surface = {}
        self.latest_decision = {}
        self.latest_twin = {}

        self.img_sub = self.create_subscription(Image, '/camera/stabilized', self.img_callback, qos_sensor)
        self.seg_sub = self.create_subscription(Image, '/twin/segmentation', self.seg_callback, qos_sensor)
        self.flow_sub = self.create_subscription(Image, '/twin/dense_flow_vis', self.flow_callback, qos_sensor)
        self.tracks_sub = self.create_subscription(String, '/temporal/tracked_hazards', self.tracks_callback, 10)
        self.surf_sub = self.create_subscription(String, '/surface/estimation', self.surface_callback, 10)
        self.dec_sub = self.create_subscription(String, '/suspension/decision', self.decision_callback, 10)
        self.twin_sub = self.create_subscription(String, '/twin/scene_summary', self.twin_callback, 10)

        self.vis_pub = self.create_publisher(Image, '/camera_digital_twin/visualization', 10)
        self.timer = self.create_timer(0.05, self.render_tick)
        self.get_logger().info(f'Visualization Node online (gui={self.gui}).')

    def img_callback(self, msg: Image):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def seg_callback(self, msg: Image):
        try:
            self.latest_seg = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def flow_callback(self, msg: Image):
        try:
            self.latest_flow = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def twin_callback(self, msg: String):
        try:
            self.latest_twin = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def tracks_callback(self, msg: String):
        try:
            self.latest_tracks = json.loads(msg.data).get('tracks', [])
        except json.JSONDecodeError:
            pass

    def surface_callback(self, msg: String):
        try:
            self.latest_surface = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def decision_callback(self, msg: String):
        try:
            self.latest_decision = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def render_tick(self):
        left = self.latest_frame.copy() if self.latest_frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
        for trk in self.latest_tracks:
            cx, cy = int(trk['cx']), int(trk['cy'])
            w, h = max(16, int(trk['w'])), max(16, int(trk['h']))
            x1, y1 = max(0, cx - w // 2), max(0, cy - h // 2)
            x2, y2 = min(left.shape[1] - 1, cx + w // 2), min(left.shape[0] - 1, cy + h // 2)
            sev = trk.get('severity', 0.0)
            color = (0, 0, 255) if sev >= 0.45 else (0, 200, 255)
            cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                left,
                f"ID:{trk['track_id']} TTI:{trk['tti_s']:.1f}s",
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

        right_top = cv2.resize(self.latest_seg, (360, 240)) if self.latest_seg is not None else np.zeros((240, 360, 3), dtype=np.uint8)
        right_bot = cv2.resize(self.latest_flow, (360, 240)) if self.latest_flow is not None else np.zeros((240, 360, 3), dtype=np.uint8)
        cv2.putText(right_top, '3D Ground/Obstacle Seg', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(right_bot, 'Full-Frame Dense Flow', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        left_r = cv2.resize(left, (640, 480))
        canvas = np.hstack([left_r, np.vstack([right_top, right_bot])])

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 74), (20, 20, 25), -1)
        state = self.latest_decision.get('state', 'INIT')
        damping = self.latest_decision.get('damping_ns_per_m', 0.0)
        surf_cls = self.latest_surface.get('surface_class', 'UNKNOWN')
        rough = self.latest_surface.get('roughness_index', 0.0)
        pts_proj = self.latest_twin.get('points_projected', 0)
        n_obs = len(self.latest_twin.get('obstacles', []))
        n_ph = len(self.latest_twin.get('potholes', []))
        cv2.putText(
            canvas,
            f"STATE: {state} | DAMPING: {damping:.0f} Ns/m | PWM: {self.latest_decision.get('pwm', 0)} | 3D PTS: {pts_proj}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            2,
        )
        cv2.putText(
            canvas,
            f"SURFACE: {surf_cls} | ROUGH: {rough:.3f} | TWIN OBS: {n_obs} POTHOLES: {n_ph} TRACKS: {len(self.latest_tracks)}",
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 240),
            1,
        )

        out_msg = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
        out_msg.header.stamp = self.get_clock().now().to_msg()
        self.vis_pub.publish(out_msg)

        if self.gui:
            try:
                cv2.imshow('Camera Digital Twin', canvas)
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
