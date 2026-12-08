#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>

#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;

class AutonomousNavigatorNode : public rclcpp::Node
{
public:
  AutonomousNavigatorNode()
  : Node("autonomous_navigator_node"),
    linear_speed_(0.28),
    angular_speed_(0.85),
    obstacle_dist_m_(0.8),
    has_scan_(false)
  {
    this->declare_parameter<double>("linear_speed", 0.28);
    this->declare_parameter<double>("angular_speed", 0.85);
    this->declare_parameter<double>("obstacle_dist_m", 0.8);

    linear_speed_ = this->get_parameter("linear_speed").as_double();
    angular_speed_ = this->get_parameter("angular_speed").as_double();
    obstacle_dist_m_ = this->get_parameter("obstacle_dist_m").as_double();

    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", 10, std::bind(&AutonomousNavigatorNode::scan_callback, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/diff_drive_controller/odom", 10,
      std::bind(&AutonomousNavigatorNode::odom_callback, this, std::placeholders::_1));

    cmd_stamped_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>(
      "/diff_drive_controller/cmd_vel", 10);
    cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    status_pub_ = this->create_publisher<std_msgs::msg::String>("/explorer/status", 10);

    timer_ = this->create_wall_timer(
      100ms, std::bind(&AutonomousNavigatorNode::control_tick, this));
    RCLCPP_INFO(this->get_logger(), "LidarExplorerRobot AutonomousNavigatorNode started.");
  }

private:
  void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    odom_x_ = msg->pose.pose.position.x;
    odom_y_ = msg->pose.pose.position.y;
  }

  void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    has_scan_ = true;
    double front_min = std::numeric_limits<double>::infinity();
    double left_min = std::numeric_limits<double>::infinity();
    double right_min = std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < msg->ranges.size(); ++i) {
      const float r = msg->ranges[i];
      if (!std::isfinite(r) || r < msg->range_min || r > msg->range_max) {
        continue;
      }
      const double angle = msg->angle_min + static_cast<double>(i) * msg->angle_increment;
      if (std::abs(angle) <= 0.45) {
        front_min = std::min(front_min, static_cast<double>(r));
      } else if (angle > 0.45 && angle <= 1.57) {
        left_min = std::min(left_min, static_cast<double>(r));
      } else if (angle < -0.45 && angle >= -1.57) {
        right_min = std::min(right_min, static_cast<double>(r));
      }
    }

    const double fallback_max = (std::isfinite(msg->range_max) && msg->range_max > 0.0f)
      ? static_cast<double>(msg->range_max) : 10.0;
    front_clear_ = std::isfinite(front_min) ? front_min : fallback_max;
    left_clear_ = std::isfinite(left_min) ? left_min : fallback_max;
    right_clear_ = std::isfinite(right_min) ? right_min : fallback_max;
  }

  void control_tick()
  {
    geometry_msgs::msg::Twist twist;
    std::string mode;

    if (!has_scan_) {
      mode = "STARTUP_CRUISE";
      twist.linear.x = 0.16;
      twist.angular.z = 0.15;
    } else if (front_clear_ < obstacle_dist_m_) {
      mode = "AVOID_TURN";
      twist.linear.x = 0.0;
      twist.angular.z = (left_clear_ >= right_clear_) ? angular_speed_ : -angular_speed_;
    } else {
      mode = "EXPLORE";
      twist.linear.x = linear_speed_;
      const double diff = std::isfinite(left_clear_ - right_clear_) ? (left_clear_ - right_clear_) : 0.0;
      twist.angular.z = std::clamp(0.25 * diff, -0.35, 0.35);
    }

    geometry_msgs::msg::TwistStamped stamped;
    stamped.header.stamp = this->get_clock()->now();
    stamped.header.frame_id = "base_link";
    stamped.twist = twist;

    cmd_stamped_pub_->publish(stamped);
    cmd_pub_->publish(twist);

    std::ostringstream oss;
    oss << "{\"mode\":\"" << mode
        << "\",\"front_m\":" << (std::isfinite(front_clear_) ? front_clear_ : 10.0)
        << ",\"x\":" << odom_x_
        << ",\"y\":" << odom_y_
        << ",\"v\":" << twist.linear.x
        << ",\"w\":" << twist.angular.z << "}";
    std_msgs::msg::String st;
    st.data = oss.str();
    status_pub_->publish(st);
  }

  double linear_speed_;
  double angular_speed_;
  double obstacle_dist_m_;
  bool has_scan_;
  double front_clear_ = 10.0;
  double left_clear_ = 10.0;
  double right_clear_ = 10.0;
  double odom_x_ = 0.0;
  double odom_y_ = 0.0;

  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_stamped_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<AutonomousNavigatorNode>());
  rclcpp::shutdown();
  return 0;
}
