#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include <chrono>

using namespace std::chrono_literals;

class VelocityPublisher : public rclcpp::Node {
public:
  VelocityPublisher() : Node("velocity_publisher") {
    this->declare_parameter<double>("linear_x", 0.25);
    this->declare_parameter<double>("angular_z", 0.15);
    linear_x_ = this->get_parameter("linear_x").as_double();
    angular_z_ = this->get_parameter("angular_z").as_double();

    vel_publisher_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    stamped_publisher_ = this->create_publisher<geometry_msgs::msg::TwistStamped>(
      "/diff_drive_controller/cmd_vel", 10);
    timer_ = this->create_wall_timer(
      100ms, std::bind(&VelocityPublisher::publishVelocity, this));
    RCLCPP_INFO(this->get_logger(), "VelocityPublisher started (v=%.2f, w=%.2f)", linear_x_, angular_z_);
  }

private:
  void publishVelocity() {
    geometry_msgs::msg::Twist vel_msg;
    vel_msg.linear.x = linear_x_;
    vel_msg.angular.z = angular_z_;
    vel_publisher_->publish(vel_msg);

    geometry_msgs::msg::TwistStamped stamped_msg;
    stamped_msg.header.stamp = this->get_clock()->now();
    stamped_msg.header.frame_id = "base_link";
    stamped_msg.twist = vel_msg;
    stamped_publisher_->publish(stamped_msg);
  }

  double linear_x_;
  double angular_z_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr vel_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr stamped_publisher_;
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VelocityPublisher>());
  rclcpp::shutdown();
  return 0;
}
