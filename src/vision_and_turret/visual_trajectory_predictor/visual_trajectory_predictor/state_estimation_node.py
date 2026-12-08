import json
import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String


class StateEstimationNode(Node):
    """6-state Constant-Acceleration Kalman filter estimating [x, y, vx, vy, ax, ay]."""

    def __init__(self):
        super().__init__('state_estimation_node')
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.P = np.eye(6) * 500.0
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ])
        self.R = np.diag([9.0, 9.0])
        self.initialized = False
        self.last_t = None
        self.last_track_id = -1

        self.sub = self.create_subscription(String, '/object/tracked', self.track_callback, 10)
        self.state_pub = self.create_publisher(Float32MultiArray, '/object/state', 10)
        self.json_pub = self.create_publisher(String, '/object/state_json', 10)
        self.get_logger().info('Motion Prediction state_estimation_node started.')

    def track_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        now = time.monotonic()
        tid = int(data.get('track_id', 1))
        zx = float(data['x'])
        zy = float(data['y'])

        if not self.initialized or tid != self.last_track_id:
            self.x = np.array([[zx], [zy], [0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
            self.P = np.eye(6) * 100.0
            self.last_t = now
            self.last_track_id = tid
            self.initialized = True
        else:
            dt = max(1e-3, min(0.25, now - self.last_t))
            self.last_t = now
            dt2 = 0.5 * dt * dt
            F = np.array([
                [1.0, 0.0, dt,  0.0, dt2, 0.0],
                [0.0, 1.0, 0.0, dt,  0.0, dt2],
                [0.0, 0.0, 1.0, 0.0, dt,  0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt ],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ])
            Q = np.diag([2.0, 2.0, 20.0, 20.0, 80.0, 80.0]) * dt
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q

            z = np.array([[zx], [zy]])
            y = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(6) - K @ self.H) @ self.P

        state_vals = [float(v) for v in self.x.flatten()]
        arr = Float32MultiArray()
        arr.data = state_vals + [float(tid)]
        self.state_pub.publish(arr)

        self.json_pub.publish(String(data=json.dumps({
            'timestamp': time.time(),
            'track_id': tid,
            'x': round(state_vals[0], 2),
            'y': round(state_vals[1], 2),
            'vx': round(state_vals[2], 2),
            'vy': round(state_vals[3], 2),
            'ax': round(state_vals[4], 2),
            'ay': round(state_vals[5], 2),
        })))


def main(args=None):
    rclpy.init(args=args)
    node = StateEstimationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
