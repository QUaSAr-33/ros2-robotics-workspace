import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


class HandDetectionNode(Node):
    """Detects target contour centroid from camera frames and publishes /hand/position & /hand/detected."""

    def __init__(self):
        super().__init__('hand_detection_node')
        self.declare_parameter('visualize', False)
        self.visualize = bool(self.get_parameter('visualize').value)

        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10
        )

        self.pub_position = self.create_publisher(Point, '/hand/position', 10)
        self.pub_detected = self.create_publisher(Bool, '/hand/detected', 10)
        self.pub_debug = self.create_publisher(Image, '/hand/debug_image', 10)

        self.bridge = CvBridge()
        self.get_logger().info(f'Hand Detection Node Started (visualize={self.visualize})')

    def image_callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        frame = cv2.resize(frame, (320, 240))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([97, 91, 43])
        upper = np.array([119, 195, 255])

        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected = False

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 100:
                detected = True
                moments = cv2.moments(largest)
                if moments['m00'] != 0:
                    cx = int(moments['m10'] / moments['m00'])
                    cy = int(moments['m01'] / moments['m00'])
                    point = Point(x=float(cx), y=float(cy), z=0.0)
                    self.pub_position.publish(point)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                    cv2.drawContours(frame, [largest], -1, (0, 255, 0), 2)
                    cv2.putText(frame, 'Target Detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    self.get_logger().debug(f'Target detected at ({cx}, {cy})')

        self.pub_detected.publish(Bool(data=detected))

        if self.pub_debug.get_subscription_count() > 0:
            dbg_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            dbg_msg.header = msg.header
            self.pub_debug.publish(dbg_msg)

        if self.visualize:
            try:
                cv2.imshow('Hand Detection', frame)
                cv2.imshow('Mask', mask)
                cv2.waitKey(1)
            except Exception:
                self.visualize = False

    def destroy_node(self):
        if self.visualize:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
