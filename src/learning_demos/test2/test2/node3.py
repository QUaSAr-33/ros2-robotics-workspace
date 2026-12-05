import rclpy
from rclpy.node import Node
from std_msgs.msg import String,Int32

class Node3(Node):
    def __init__(self):
        super().__init__("node3")
        self.subscriber=self.create_subscription(String,'topic2',self.listener_callback,10)
        self.publisher=self.create_publisher(Int32,'topic3',10)
    def listener_callback(self,msg):
        if msg.data=="odd":
            output="The number is odd"
            feedback =1
        elif msg.data=="even":
            output="The number is even"
            feedback = 0
        else:
            output="Invalid input"
            feedback = -1
        self.publisher.publish(Int32(data=feedback))
        self.get_logger().info(output)
def main(args=None):
    rclpy.init(args=args)
    node=Node3()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
if __name__=='__main__':
    main()