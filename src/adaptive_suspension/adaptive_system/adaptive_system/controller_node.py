import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller_node')
        self.declare_parameter('kp', 1.0)
        self.declare_parameter('setpoint', 10.0)
        self.kp = self.get_parameter('kp').value
        self.setpoint = self.get_parameter('setpoint').value
        self.subscription = self.create_subscription(Float32, 'filtered_data', self.callback, 10)
    def callback(self, msg):
        error = self.setpoint - msg.data
        control_signal = self.kp * error
        self.get_logger().info(f'Control Signal: {control_signal:.2f}')
def main(args=None):
    rclpy.init(args=args)
    controller_node = ControllerNode()
    rclpy.spin(controller_node)
    controller_node.destroy_node()
    rclpy.shutdown()
if __name__ == '__main__':    main()