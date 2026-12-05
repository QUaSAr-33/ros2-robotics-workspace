import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import threading
import queue

class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')
        self.declare_parameter('frame_width', 640)
        self.declare_parameter('frame_height', 480)
        self.declare_parameter('fps', 30)
        self.declare_parameter('visualize', True)
        width = self.get_parameter('frame_width').value
        height = self.get_parameter('frame_height').value
        fps = self.get_parameter('fps').value
        self.visualize = self.get_parameter('visualize').value
        self.publisher_ = self.create_publisher(Image, 'camera/image', 5)
        self.timer = self.create_timer(1.0 / fps, self.publish_image)

        # Open camera with preferred backend and validate
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.get_logger().error('Failed to open camera device, check /dev/video0 and permissions')
            raise RuntimeError('Camera open failed')

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.bridge = CvBridge()
        self.target_width = width
        self.target_height = height
        self.frame_queue = queue.Queue(maxsize=10)
        self.current_frame = None
        self.capture_thread = threading.Thread(target=self.capture_loop)
        self.capture_thread.daemon = True
        self.capture_thread.start()

        if self.visualize:
            cv2.namedWindow('Camera Feed', cv2.WINDOW_NORMAL)
            self.display_timer = self.create_timer(0.033, self.display_frame)

    def capture_loop(self):
        while rclpy.ok():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.resize(frame, (self.target_width, self.target_height))
                try:
                    self.frame_queue.put(frame, timeout=0.1)
                except queue.Full:
                    # Drop oldest frame
                    self.frame_queue.get()
                    self.frame_queue.put(frame)

    def publish_image(self):
        if not self.frame_queue.empty():
            frame = self.frame_queue.get()
            self.current_frame = frame.copy()
            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            self.publisher_.publish(msg)
    def display_frame(self):
        if self.current_frame is not None:
            cv2.imshow('Camera Feed', self.current_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.get_logger().info('Shutting down camera node')
            rclpy.shutdown()
    def destroy_node(self):
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()
def main(args=None):
    rclpy.init(args=args)
    camera_node = CameraNode()
    try:
        rclpy.spin(camera_node)
    finally:
        camera_node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()