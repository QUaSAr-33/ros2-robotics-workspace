#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "std_msgs/msg/string.hpp"

class OdometryMonitorNode : public rclcpp::Node
{
public:
  OdometryMonitorNode()
  : Node("odometry_monitor_node"), has_prev_(false), distance_m_(0.0), min_range_m_(10.0)
  {
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/diff_drive_controller/odom", 10,
      std::bind(&OdometryMonitorNode::odom_cb, this, std::placeholders::_1));
    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", 10,
      std::bind(&OdometryMonitorNode::scan_cb, this, std::placeholders::_1));
    path_pub_ = this->create_publisher<nav_msgs::msg::Path>("/explorer/path", 10);
    telem_pub_ = this->create_publisher<std_msgs::msg::String>("/explorer/telemetry", 10);
    path_.header.frame_id = "odom";
    RCLCPP_INFO(this->get_logger(), "LidarExplorerRobot OdometryMonitorNode started.");
  }

private:
  void scan_cb(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    double m = std::numeric_limits<double>::infinity();
    for (float r : msg->ranges) {
      if (std::isfinite(r) && r >= msg->range_min && r <= msg->range_max) {
        m = std::min(m, static_cast<double>(r));
      }
    }
    if (std::isfinite(m)) {
      min_range_m_ = m;
    }
  }

  void odom_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    const double x = msg->pose.pose.position.x;
    const double y = msg->pose.pose.position.y;
    if (has_prev_) {
      const double step = std::hypot(x - prev_x_, y - prev_y_);
      distance_m_ += step;
      if (step < 0.02 && !path_.poses.empty()) {
        publish_telemetry(x, y);
        return;
      }
    }
    prev_x_ = x;
    prev_y_ = y;
    has_prev_ = true;

    geometry_msgs::msg::PoseStamped pose;
    pose.header = msg->header;
    pose.pose = msg->pose.pose;
    path_.header.stamp = msg->header.stamp;
    path_.poses.push_back(pose);
    if (path_.poses.size() > 500) {
      path_.poses.erase(path_.poses.begin());
    }
    path_pub_->publish(path_);
    publish_telemetry(x, y);
  }

  void publish_telemetry(double x, double y)
  {
    std::ostringstream oss;
    oss << "{\"x\":" << x << ",\"y\":" << y
        << ",\"distance_traveled_m\":" << distance_m_
        << ",\"min_obstacle_m\":" << min_range_m_
        << ",\"path_poses\":" << path_.poses.size() << "}";
    std_msgs::msg::String out;
    out.data = oss.str();
    telem_pub_->publish(out);
  }

  bool has_prev_;
  double prev_x_ = 0.0;
  double prev_y_ = 0.0;
  double distance_m_;
  double min_range_m_;
  nav_msgs::msg::Path path_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr telem_pub_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OdometryMonitorNode>());
  rclcpp::shutdown();
  return 0;
}
