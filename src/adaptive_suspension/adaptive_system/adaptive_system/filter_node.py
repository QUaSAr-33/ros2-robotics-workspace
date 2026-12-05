import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
class FilterNode(Node):
    def __init__(self):
        super().__init__('filter_node')
        self.declare_parameter('window_size', 5)
        self.window_size = self.get_parameter('window_size').value
        self.buffer = []
        self.subscription = self.create_subscription(Float32, 'raw_data', self.callback, 10)
        self.publisher_ = self.create_publisher(Float32, 'filtered_data', 10)
    def callback(self, msg):
        self.buffer.append(msg.data)
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        filtered_value = sum(self.buffer) / len(self.buffer)
        out_msg = Float32()
        out_msg.data = filtered_value
        self.publisher_.publish(out_msg)
        self.get_logger().info(f'Filtered: {filtered_value:.2f}')
    
def main(args=None):
    rclpy.init(args=args)
    filter_node = FilterNode()
    rclpy.spin(filter_node)
    filter_node.destroy_node()
    rclpy.shutdown()
if __name__ == '__main__':    main()