import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import math
import time
class TrackingNode(Node):

    def __init__(self):
        super().__init__('tracking_node')

        self.subscription = self.create_subscription(
            String,
            '/detections',
            self.callback,
            10
        )

        self.publisher_ = self.create_publisher(
            String,
            '/tracked_targets',
            10
        )

        self.targets = {}  # id → state
        self.next_id = 0

        self.alpha = 0.6  # smoothing factor

        self.get_logger().info("Tracking Node Started")

    def callback(self, msg):
        data = json.loads(msg.data)
        detections = data.get("objects", [])

        updated_targets = {}

        # Match detections to existing targets
        for det in detections:
            best_id = None
            best_dist = float('inf')

            for tid, t in self.targets.items():
                dist = self.distance(det, t)

                if dist < best_dist and dist < 100:  # threshold
                    best_dist = dist
                    best_id = tid

            if best_id is not None:
                updated_targets[best_id] = self.update_target(self.targets[best_id], det)
            else:
                updated_targets[self.next_id] = self.create_target(det)
                self.next_id += 1

        # Replace targets
        self.targets = updated_targets

        # Publish
        out = {"targets": list(self.targets.values())}
        msg_out = String()
        msg_out.data = json.dumps(out)

        self.publisher_.publish(msg_out)

    def create_target(self, det):
        return {
            "id": self.next_id,
            "type": det["type"],
            "x": det["x"],
            "y": det["y"],
            "vx": 0.0,
            "vy": 0.0,
            "last_time": time.time()
        }

    def update_target(self, old, det):
        now = time.time()
        dt = now - old["last_time"]

        # smoothing
        x = self.alpha * det["x"] + (1 - self.alpha) * old["x"]
        y = self.alpha * det["y"] + (1 - self.alpha) * old["y"]

        vx = (x - old["x"]) / dt if dt > 0 else 0
        vy = (y - old["y"]) / dt if dt > 0 else 0

        return {
            "id": old["id"],
            "type": det["type"],
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "last_time": now
        }

    def distance(self, det, target):
        return math.sqrt((det["x"] - target["x"])**2 +
                         (det["y"] - target["y"])**2)


def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()