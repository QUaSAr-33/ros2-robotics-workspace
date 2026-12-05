import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32
import json
import time
import threading
from collections import deque

from .topics import (
    TOPIC_BUMP_EVENTS, TOPIC_VEHICLE_SPEED,
    TOPIC_PREDETECTION, make_predetection_event
)


class QueuedBump:
    """A bump event tracked in distance domain."""
    __slots__ = ['bump', 'distance_remaining', 'enqueue_time']

    def __init__(self, bump: dict, distance: float, enqueue_time: float):
        self.bump = bump
        self.distance_remaining = distance
        self.enqueue_time = enqueue_time


class PredetectionNode(Node):
    def __init__(self):
        super().__init__('predetection_node')

        # ── Parameters ─────────────────────────────────────────
        self.declare_parameter('lookahead_distance_m', 0.50)
        self.declare_parameter('trigger_distance_m', 0.05)   # NEW
        self.declare_parameter('min_speed_mps', 0.3)
        self.declare_parameter('max_queue_depth', 20)

        self.lookahead = self.get_parameter('lookahead_distance_m').value
        self.trigger_dist = self.get_parameter('trigger_distance_m').value
        self.min_speed = self.get_parameter('min_speed_mps').value
        self.max_q_depth = self.get_parameter('max_queue_depth').value

        # ── State ─────────────────────────────────────────────
        self._lock = threading.Lock()
        self._queue = deque(maxlen=self.max_q_depth)
        self._current_speed = 0.0
        self._last_update_time = time.time()
        self._seen_bump_ids = set()

        # ── Subscriptions ────────────────────────────────────
        self.create_subscription(
            String, TOPIC_BUMP_EVENTS, self.bumps_callback, 10)
        self.create_subscription(
            Float32, TOPIC_VEHICLE_SPEED, self.speed_callback, 10)

        # ── Publisher ─────────────────────────────────────────
        self.pub_predetect = self.create_publisher(
            String, TOPIC_PREDETECTION, 10)

        # ── Timer ─────────────────────────────────────────────
        self.timer = self.create_timer(0.02, self.dispatch_tick)

        self.get_logger().info(
            f'Improved predetection_node ready | lookahead={self.lookahead}m')

    # ── Callbacks ─────────────────────────────────────────────

    def speed_callback(self, msg: Float32):
        self._current_speed = float(msg.data)

    def bumps_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        bumps = data.get('bumps', [])
        if not bumps:
            return

        now = time.time()

        with self._lock:
            for bump in bumps:
                bump_id = bump.get('id', -1)

                if bump_id in self._seen_bump_ids:
                    continue

                qb = QueuedBump(
                    bump=bump,
                    distance=self.lookahead,
                    enqueue_time=now
                )

                self._queue.append(qb)
                self._seen_bump_ids.add(bump_id)

    # ── Dispatch Logic (IMPROVED) ─────────────────────────────

    def dispatch_tick(self):
        now = time.time()
        dt = now - self._last_update_time
        self._last_update_time = now

        speed = self._current_speed

        to_fire = []

        with self._lock:
            remaining = deque()

            for qb in self._queue:
                # Update distance dynamically
                if speed >= self.min_speed:
                    qb.distance_remaining -= speed * dt
                else:
                    qb.distance_remaining -= 0.01  # slow decay fallback

                # Trigger BEFORE impact
                if qb.distance_remaining <= self.trigger_dist:
                    to_fire.append(qb)
                else:
                    remaining.append(qb)

            self._queue = remaining

        if not to_fire:
            return

        bumps_fired = [qb.bump for qb in to_fire]

        event_json = make_predetection_event(
            bump_list=bumps_fired,
            arrival_time=now,
            speed_mps=self._current_speed,
        )

        self.pub_predetect.publish(String(data=event_json))

        max_sev = max(b.get('severity', 0) for b in bumps_fired)

        self.get_logger().info(
            f'PREDETECTION (IMPROVED): {len(bumps_fired)} bump(s) | '
            f'max_severity={max_sev} | speed={self._current_speed:.2f}m/s'
        )

    def destroy_node(self):
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PredetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()