import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


from cv_bridge import CvBridge


from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

import cv2

import time


class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')


        # Parameters

        self.declare_parameter('device_id', 0)
        self.declare_parameter('video_path', '')
        self.declare_parameter('synthetic', False)
        self.declare_parameter('fps', 30)
        self.declare_parameter('width', 640)
        self.declare_parameter('height',480)

        self.device_id = self.get_parameter('device_id').value
        self.video_path = str(self.get_parameter('video_path').value)
        self.use_synthetic = bool(self.get_parameter('synthetic').value)
        self.fps = self.get_parameter('fps').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value


        # QOS Profile

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,history=HistoryPolicy.KEEP_LAST,depth=10)


        # Publishers

        self.bgr_pub = self.create_publisher(Image,'/camera/image_raw',qos)
        self.info_pub = self.create_publisher(CameraInfo,'/camera/camera_info',qos)
        self.bridge = CvBridge()



        # Preallocation of BGR8
        self.img_msg = Image()
        self.img_msg.header.frame_id = "camera_link"



        # Camera setup (with video and synthetic fallback)
        self.cap = None
        self._synth_idx = 0
        self._fail_count = 0
        if not self.use_synthetic:
            if self.video_path:
                self.cap = cv2.VideoCapture(self.video_path)
            else:
                self.cap = cv2.VideoCapture(self.device_id, cv2.CAP_V4L2)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap.set(cv2.CAP_PROP_FPS, self.fps)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not self.cap.isOpened():
                self.get_logger().warning("Camera unavailable; switching to synthetic vision scene.")
                self.use_synthetic = True
                self.cap.release()
                self.cap = None
            else:
                for _ in range(5):
                    self.cap.read()
                actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.get_logger().info(f"Camera Initialized: {actual_width}X{actual_height} at {actual_fps} fps.")


        self.frame_count = 0
        self.last_diag_time = time.time()


        # Multi-Threading setup

        self.capture_cb = MutuallyExclusiveCallbackGroup()
        self.diag_cb = MutuallyExclusiveCallbackGroup()


        self.diag_timer = self.create_timer(1.0,self.log_diagnostics,callback_group=self.diag_cb)
        self.timer = self.create_timer(1.0/self.fps, self.capture_frame,callback_group=self.capture_cb)



        # Camera Info

        self.camera_info_msg = CameraInfo()
        self.camera_info_msg.distortion_model = "plumb_bob"
        self.camera_info_msg.width = self.width
        self.camera_info_msg.height = self.height
        self.camera_info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        # K Matrix

        self.camera_info_msg.k = [
            525.0, 0.0, 320.0,
            0.0, 525.0, 240.0,
            0.0, 0.0, 1.0
        ]

        # Projection Matrix

        self.camera_info_msg.p = [
            525.0, 0.0, 320.0, 0.0,
            0.0, 525.0, 240.0, 0.0,
            0.0, 0.0, 1.0, 0.0
        ]

        # Rotation Matrix

        self.camera_info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.camera_info_msg.header.frame_id = "camera_link"

        self.tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info("Camera Node started")
    def _generate_synthetic_frame(self):
        import numpy as np
        t = self._synth_idx
        self._synth_idx += 1
        frame = np.full((self.height, self.width, 3), 30, dtype=np.uint8)
        cx1 = int(self.width * 0.5 + 180 * np.cos(t * 0.06))
        cy1 = int(self.height * 0.5 + 110 * np.sin(t * 0.08))
        cx2 = int(self.width * 0.5 - 150 * np.sin(t * 0.05))
        cy2 = int(self.height * 0.5 + 90 * np.cos(t * 0.07))
        cv2.circle(frame, (cx1, cy1), 28, (20, 20, 235), -1)
        cv2.rectangle(frame, (cx2 - 30, cy2 - 22), (cx2 + 30, cy2 + 22), (235, 110, 20), -1)
        cv2.putText(frame, f"SYNTH {t}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        return frame

    def capture_frame(self):
        if self.use_synthetic or self.cap is None:
            ret, frame = True, self._generate_synthetic_frame()
        else:
            ret, frame = self.cap.read()
            if not ret and self.video_path:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            if not ret or frame is None:
                self._fail_count += 1
                if self._fail_count > 10:
                    self.get_logger().warning("Camera read failed; switching to synthetic fallback.")
                    self.use_synthetic = True
                return
            self._fail_count = 0
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

        # Capture timestamp
        capture_time_ros = self.get_clock().now()
        capture_stamp = capture_time_ros.to_msg()
        
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            self.get_logger().error(f"Unexpected frame encoding. Shape: {frame.shape}",throttle_duration_sec=1.0)
            return
        

        self.frame_count += 1


        cv_msg = self.bridge.cv2_to_imgmsg(frame,encoding='bgr8')

        self.img_msg.header.stamp = capture_stamp
        self.img_msg.height = cv_msg.height
        self.img_msg.width = cv_msg.width
        self.img_msg.encoding = cv_msg.encoding
        self.img_msg.is_bigendian = cv_msg.is_bigendian
        self.img_msg.step = cv_msg.step
        self.img_msg.data = cv_msg.data
        
        self.bgr_pub.publish(self.img_msg)


        # track latency
        publish_time_ros = self.get_clock().now()
        latency_ms = (publish_time_ros - capture_time_ros).nanoseconds / 1e6

        self.camera_info_msg.header.stamp = capture_stamp
        self.info_pub.publish(self.camera_info_msg)
        self.publish_camera_tf(capture_stamp)


        if latency_ms > 5.0:
            self.get_logger().warning(f" High camera publisher latency: {latency_ms:.2f} ms",throttle_duration_sec=2.0)
        
    


    def log_diagnostics(self):


        current_time = time.time()
        elapsed = current_time - self.last_diag_time
        if elapsed > 0:
            actual_fps = self.frame_count / elapsed
            
            if actual_fps < (self.fps * 0.8):
                 self.get_logger().info(f"PERF WARNING | FPS: {actual_fps:.1f} (Requested: {self.fps})")
            else:
                 self.get_logger().info(f"Diagnostics | FPS: {actual_fps:.1f}")
        

        self.frame_count = 0
        self.last_diag_time = current_time
    def publish_camera_tf(self, stamp):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "world"
        t.child_frame_id = "camera_link"
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0

        self.tf_broadcaster.sendTransform(t)

    def destroy_node(self):
        if hasattr(self,'cap') and self.cap is not None and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    try:
        node = CameraNode()

        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()

    except KeyboardInterrupt:
        pass

    except Exception as e:
        print(f"Node crashed: {e}")

    finally:
        if 'node' in locals():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

