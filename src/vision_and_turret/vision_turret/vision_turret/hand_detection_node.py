import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point
from std_msgs.msg import Bool
from cv_bridge import CvBridge
import cv2
import numpy as np


class HandDetectionNode(Node):

    def __init__(self):
        super().__init__('hand_detection_node')

        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.pub_position = self.create_publisher(Point, '/hand/position', 10)
        self.pub_detected = self.create_publisher(Bool, '/hand/detected', 10)

        self.bridge = CvBridge()

        self.get_logger().info("Hand Detection Node Started")

    def image_callback(self, msg):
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

                M = cv2.moments(largest)

                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                    point = Point()
                    point.x = float(cx)
                    point.y = float(cy)
                    point.z = 0.0

                    self.pub_position.publish(point)

                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                    cv2.drawContours(frame, [largest], -1, (0, 255, 0), 2)
                    cv2.putText(frame, "Hand Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    print(f"Hand detected at: ({cx}, {cy})")
                else:
                    print("Hand detected but moments calculation failed.")
            else:
                print("Contours found but area is too small.")
        else:            print("No contours found.")


        self.pub_detected.publish(Bool(data=detected))

        cv2.imshow("Hand Detection", frame)
        cv2.imshow("Mask", mask)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = HandDetectionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()