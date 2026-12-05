import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Int32

class Node2(Node):
    def __init__(self):
        super().__init__('node2')
        self.subscriber = self.create_subscription(Int32,'topic1',self.listener_callback,10)
        self.publisher = self.create_publisher(String,'topic2',10)
    def listener_callback(self,msg):
        num = msg.data
        res=String()
        if num % 2 == 0:
            res.data = "even"
        else:
            res.data = "odd"
        self.publisher.publish(res)
        self.get_logger().info(f"Received: {num} Published {res.data}")
def main(args=None):
    rclpy.init(args=args)
    node = Node2()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
if __name__ == '__main__':
    main()