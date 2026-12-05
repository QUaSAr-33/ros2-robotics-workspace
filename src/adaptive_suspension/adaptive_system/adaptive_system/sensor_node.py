import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
import random


class SensorNode(Node):
    def __init__(self):
        super().__init__('sensor_node')
        self.declare_parameter('noise_level', 0.5)
        self.declare_parameter('rate', 1.0)
        self.noise = self.get_parameter('noise_level').value
        self.rate = self.get_parameter('rate').value
        self.publisher_ = self.create_publisher(Float32, 'raw_data', 10)
        self.timer = self.create_timer(1.0 / self.rate, self.publish_data)
    def publish_data(self):
        true_value = 10.0
        noisy = true_value + random.uniform(-self.noise, self.noise)
        msg = Float32()
        msg.data = noisy
        self.publisher_.publish(msg)
        self.get_logger().info(f'Raw: {noisy:.2f}')
def main(args=None):
    rclpy.init(args=args)
    sensor_node = SensorNode()
    rclpy.spin(sensor_node)
    sensor_node.destroy_node()
    rclpy.shutdown()
if __name__ == '__main__':    main()