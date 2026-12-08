import json
import math
import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


class ActionNode(Node):
    """Unified ESP32/Arduino hardware serial driver + RViz2/Gazebo ballistic simulation."""

    BEHAVIOR_COLORS = {
        'SCAN_IDLE': (180, 180, 180),
        'FOLLOW_YELLOW': (0, 225, 255),
        'CHAOS_WEIRD': (255, 140, 20),
        'ATTACK_RED': (40, 40, 255),
    }

    def __init__(self):
        super().__init__('action_node')
        self.declare_parameter('simulation_mode', True)
        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baud_rate', 115200)
        self.declare_parameter('use_gz_sim', False)
        self.declare_parameter('world_name', 'chaos_turret_world')
        self.declare_parameter('rate_hz', 30.0)
        self.declare_parameter('muzzle_speed_mps', 7.5)

        self.sim_mode = bool(self.get_parameter('simulation_mode').value)
        self.serial_port = str(self.get_parameter('serial_port').value)
        self.baud_rate = int(self.get_parameter('baud_rate').value)
        self.use_gz = bool(self.get_parameter('use_gz_sim').value)
        self.world_name = str(self.get_parameter('world_name').value)
        rate_hz = max(5.0, float(self.get_parameter('rate_hz').value))
        self.muzzle_speed = float(self.get_parameter('muzzle_speed_mps').value)

        self.pan_deg = 90.0
        self.tilt_deg = 90.0
        self.cmd_pan_deg = 90.0
        self.cmd_tilt_deg = 90.0
        self.flywheel_cmd = False
        self.flywheel_rpm = 0.0
        self.behavior = 'SCAN_IDLE'
        self.behavior_code = 0
        self.target_type = 'none'
        self.target_nx = 0.5
        self.target_ny = 0.5
        self.shots_fired = 0
        self.projectiles = []
        self.next_proj_id = 1
        self.latest_det_img = None
        self.last_t = time.monotonic()
        self.last_serial_tx = ''
        self.last_serial_rx = ''
        self.serial_conn = None

        if not self.sim_mode:
            self._open_serial()

        self.gz_node = None
        self.gz_pose_v = None
        self.gz_bool = None
        self._gz_backoff = 0
        if self.use_gz:
            self._init_gz()

        self.bridge = CvBridge()
        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.sub_cmd = self.create_subscription(String, '/turret/command', self.cmd_callback, 10)
        self.sub_img = self.create_subscription(Image, '/detections', self.img_callback, best_effort)

        self.pub_joints = self.create_publisher(JointState, '/joint_states', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/turret/projectiles', 10)
        self.pub_hud = self.create_publisher(Image, '/turret/hud_image', 10)
        self.pub_status = self.create_publisher(String, '/turret/status', 10)
        self.pub_serial = self.create_publisher(String, '/turret/serial_tx', 10)

        self.timer = self.create_timer(1.0 / rate_hz, self.step_tick)
        self.get_logger().info(
            f'Chaos Agent Turret Action Node Started (sim={self.sim_mode}, gz={self.use_gz}, port={self.serial_port})'
        )

    def _open_serial(self):
        try:
            import serial
            self.serial_conn = serial.Serial(self.serial_port, self.baud_rate, timeout=0.05)
            self.get_logger().info(f'Connected to ESP32/Arduino at {self.serial_port} @ {self.baud_rate}')
        except Exception as exc:
            self.get_logger().warn(f'Serial port {self.serial_port} unavailable ({exc}); running hardware dry-run.')
            self.serial_conn = None

    def _init_gz(self):
        try:
            from gz.msgs10.boolean_pb2 import Boolean
            from gz.msgs10.pose_v_pb2 import Pose_V
            from gz.transport13 import Node as GzNode
            self.gz_node = GzNode()
            self.gz_pose_v = Pose_V
            self.gz_bool = Boolean
        except Exception as exc:
            self.get_logger().warn(f'gz.transport13 unavailable ({exc}); disabling Gazebo projectile bridge.')
            self.use_gz = False

    def img_callback(self, msg: Image):
        try:
            self.latest_det_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def cmd_callback(self, msg: String):
        try:
            cmd = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        self.cmd_pan_deg = float(cmd.get('pan_deg', self.cmd_pan_deg))
        self.cmd_tilt_deg = float(cmd.get('tilt_deg', self.cmd_tilt_deg))
        self.flywheel_cmd = bool(cmd.get('flywheel', False))
        self.behavior = str(cmd.get('behavior', self.behavior))
        self.behavior_code = int(cmd.get('behavior_code', 0))
        self.target_type = str(cmd.get('target_type', 'none'))
        self.target_nx = float(cmd.get('target_x', 0.5))
        self.target_ny = float(cmd.get('target_y', 0.5))
        fire_now = bool(cmd.get('fire', False))

        serial_line = (
            f"P{int(round(self.cmd_pan_deg))} "
            f"T{int(round(self.cmd_tilt_deg))} "
            f"F{1 if self.flywheel_cmd else 0} "
            f"S{1 if fire_now else 0} "
            f"B{self.behavior_code}"
        )
        self.last_serial_tx = serial_line
        self.pub_serial.publish(String(data=serial_line))

        if self.serial_conn is not None:
            try:
                self.serial_conn.write((serial_line + '\n').encode())
                if self.serial_conn.in_waiting > 0:
                    self.last_serial_rx = self.serial_conn.readline().decode(errors='ignore').strip()
            except Exception as exc:
                self.get_logger().warn(f'Serial TX error: {exc}', throttle_duration_sec=2.0)

        if fire_now:
            self._spawn_projectile()

    def _muzzle_pose_dir(self) -> tuple[np.ndarray, np.ndarray]:
        yaw = math.radians(self.pan_deg - 90.0)
        pitch = math.radians(90.0 - self.tilt_deg)
        dx = math.cos(pitch) * math.cos(yaw)
        dy = math.cos(pitch) * math.sin(yaw)
        dz = math.sin(pitch)
        direction = np.array([dx, dy, dz], dtype=float)
        pivot = np.array([0.0, 0.0, 0.23], dtype=float)
        muzzle = pivot + 0.20 * direction
        return muzzle, direction

    def _spawn_projectile(self):
        muzzle, direction = self._muzzle_pose_dir()
        vel = direction * self.muzzle_speed
        self.shots_fired += 1
        self.projectiles.append({
            'id': self.next_proj_id,
            'pos': muzzle.copy(),
            'vel': vel,
            'trail': [muzzle.copy()],
            'age': 0.0,
        })
        self.next_proj_id += 1

    def step_tick(self):
        now = time.monotonic()
        dt = max(1e-3, min(0.1, now - self.last_t))
        self.last_t = now

        # Servo slew dynamics & flywheel RPM response
        self.pan_deg += max(-180.0 * dt, min(180.0 * dt, self.cmd_pan_deg - self.pan_deg))
        self.tilt_deg += max(-150.0 * dt, min(150.0 * dt, self.cmd_tilt_deg - self.tilt_deg))
        target_rpm = 18000.0 if self.flywheel_cmd else 0.0
        self.flywheel_rpm += (target_rpm - self.flywheel_rpm) * min(1.0, dt * 7.5)

        # Ballistic projectile physics
        alive = []
        for proj in self.projectiles:
            proj['age'] += dt
            proj['vel'][2] -= 9.81 * dt
            proj['pos'] = proj['pos'] + proj['vel'] * dt
            proj['trail'].append(proj['pos'].copy())
            if len(proj['trail']) > 16:
                proj['trail'].pop(0)
            if proj['age'] < 1.8 and proj['pos'][2] >= 0.0:
                alive.append(proj)
        self.projectiles = alive[-12:]

        self._publish_joint_states()
        self._publish_markers()
        if self.use_gz:
            self._sync_gz()
        self._publish_hud()

        self.pub_status.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'mode': 'sim' if self.sim_mode else 'hardware',
            'behavior': self.behavior,
            'target_type': self.target_type,
            'pan_deg': round(self.pan_deg, 2),
            'tilt_deg': round(self.tilt_deg, 2),
            'flywheel_rpm': round(self.flywheel_rpm, 1),
            'shots_fired': self.shots_fired,
            'active_projectiles': len(self.projectiles),
            'serial_tx': self.last_serial_tx,
            'serial_rx': self.last_serial_rx,
            'hardware_connected': self.serial_conn is not None,
        })))

    def _publish_joint_states(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ['pan_joint', 'tilt_joint']
        js.position = [
            float(math.radians(self.pan_deg - 90.0)),
            float(math.radians(90.0 - self.tilt_deg)),
        ]
        self.pub_joints.publish(js)

    def _publish_markers(self):
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        muzzle, direction = self._muzzle_pose_dir()

        # Aim laser line
        aim = Marker()
        aim.header.frame_id = 'world'
        aim.header.stamp = stamp
        aim.ns = 'turret_aim'
        aim.id = 0
        aim.type = Marker.LINE_STRIP
        aim.action = Marker.ADD
        aim.scale.x = 0.012
        aim.color = (
            ColorRGBA(r=1.0, g=0.1, b=0.1, a=0.95)
            if self.behavior == 'ATTACK_RED'
            else ColorRGBA(r=0.95, g=0.85, b=0.1, a=0.75)
        )
        p0 = Point(x=float(muzzle[0]), y=float(muzzle[1]), z=float(muzzle[2]))
        end = muzzle + direction * 2.6
        p1 = Point(x=float(end[0]), y=float(end[1]), z=float(max(0.02, end[2])))
        aim.points = [p0, p1]
        ma.markers.append(aim)

        # Projectile spheres + short wakes
        for idx, proj in enumerate(self.projectiles):
            m = Marker()
            m.header.frame_id = 'world'
            m.header.stamp = stamp
            m.ns = 'projectiles'
            m.id = idx + 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(proj['pos'][0])
            m.pose.position.y = float(proj['pos'][1])
            m.pose.position.z = float(proj['pos'][2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.065
            m.color = ColorRGBA(r=1.0, g=0.45, b=0.05, a=1.0)
            ma.markers.append(m)

            t = Marker()
            t.header = m.header
            t.ns = 'projectile_trails'
            t.id = idx + 100
            t.type = Marker.LINE_STRIP
            t.action = Marker.ADD
            t.scale.x = 0.018
            t.color = ColorRGBA(r=1.0, g=0.7, b=0.1, a=0.8)
            t.points = [Point(x=float(pt[0]), y=float(pt[1]), z=float(pt[2])) for pt in proj['trail']]
            ma.markers.append(t)

        self.pub_markers.publish(ma)

    def _sync_gz(self):
        if self.gz_node is None:
            return
        if self._gz_backoff > 0:
            self._gz_backoff -= 1
            return
        pv = self.gz_pose_v()
        for slot in range(6):
            p = pv.pose.add()
            p.name = f'proj_{slot}'
            if slot < len(self.projectiles):
                pos = self.projectiles[slot]['pos']
                p.position.x, p.position.y, p.position.z = float(pos[0]), float(pos[1]), float(pos[2])
            else:
                p.position.x, p.position.y, p.position.z = 0.0, 0.0, -5.0
            p.orientation.w = 1.0
        try:
            ok, _ = self.gz_node.request(f'/world/{self.world_name}/set_pose_vector', pv, self.gz_pose_v, self.gz_bool, 35)
            if not ok:
                self._gz_backoff = 15
        except Exception:
            self._gz_backoff = 30

    def _publish_hud(self):
        if self.latest_det_img is not None:
            cam = cv2.resize(self.latest_det_img, (480, 360))
        else:
            cam = np.full((360, 480, 3), 32, dtype=np.uint8)

        panel = np.full((360, 320, 3), (24, 26, 32), dtype=np.uint8)
        b_col = self.BEHAVIOR_COLORS.get(self.behavior, (200, 200, 200))
        cv2.rectangle(panel, (12, 12), (308, 56), b_col, 2)
        cv2.putText(panel, self.behavior, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, b_col, 2)

        lines = [
            f"MODE: {'SIM' if self.sim_mode else 'HARDWARE'} | TGT: {self.target_type}",
            f"PAN : {self.pan_deg:6.1f} deg (cmd {self.cmd_pan_deg:5.1f})",
            f"TILT: {self.tilt_deg:6.1f} deg (cmd {self.cmd_tilt_deg:5.1f})",
            f"FLYWHEEL: {int(self.flywheel_rpm):5d} RPM",
            f"SHOTS FIRED: {self.shots_fired} (in air: {len(self.projectiles)})",
            f"SERIAL: {self.last_serial_tx or 'IDLE'}",
        ]
        for i, txt in enumerate(lines):
            cv2.putText(panel, txt, (14, 86 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 225, 225), 1)

        # Top-down turret azimuth & shot radar in bottom-right
        rcx, rcy = 160, 290
        cv2.circle(panel, (rcx, rcy), 54, (75, 80, 90), 1)
        yaw = math.radians(self.pan_deg - 90.0)
        bx = int(rcx + 48 * math.sin(-yaw))
        by = int(rcy - 48 * math.cos(yaw))
        cv2.line(panel, (rcx, rcy), (bx, by), b_col, 3)
        for proj in self.projectiles:
            px = int(rcx - proj['pos'][1] * 22)
            py = int(rcy - proj['pos'][0] * 22)
            if 235 <= py <= 350 and 10 <= px <= 310:
                cv2.circle(panel, (px, py), 4, (0, 140, 255), -1)

        hud = np.hstack([cam, panel])
        msg = self.bridge.cv2_to_imgmsg(hud, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub_hud.publish(msg)

    def destroy_node(self):
        if self.serial_conn is not None:
            try:
                self.serial_conn.write(b'P90 T90 F0 S0 B0\n')
                self.serial_conn.close()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ActionNode()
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
