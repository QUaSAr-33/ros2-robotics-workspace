import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
class Node1(Node):
     def __init__(self):
         super().__init__('node1')
         self.publisher_ = self.create_publisher(Int32, 'topic1', 10)
         self.subscriber=self.create_subscription(Int32,'topic3',self.feedback_callback,10)
         self.i = 0
         self.timer = self.create_timer(1.0,self.timer_callback)
     def timer_callback(self):
         msg = Int32()
         
         msg.data = self.i
         self.publisher_.publish(msg)
         self.get_logger().info('Publishing: "%d"' % msg.data)
         self.i += 1
     def feedback_callback(self,msg):
         res = msg.data
         if res ==1:
             out = "odd"
         elif res==0:
             out = "even"
         else:
             out ="unknown"
         self.get_logger().info(f"Message received at the end {out}")
def main(args=None):
    rclpy.init(args=args)
    node= Node1()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
if __name__ == '__main__':
    main()