#include "gazebo_simulation_suspension_system/damper_telemetry_node.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace gazebo_simulation_suspension_system
{

DamperTelemetryNode::DamperTelemetryNode()
: Node("damper_telemetry_node"),
  coil_resistance_ohm_(2.4),
  window_size_(100),
  peak_accel_(0.0)
{
  this->declare_parameter<double>("coil_resistance_ohm", 2.4);
  this->declare_parameter<int>("window_size", 100);

  coil_resistance_ohm_ = this->get_parameter("coil_resistance_ohm").as_double();
  window_size_ = static_cast<std::size_t>(
    std::max<int64_t>(1, this->get_parameter("window_size").as_int()));

  status_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
    "/damper/status", 10,
    std::bind(&DamperTelemetryNode::status_callback, this, std::placeholders::_1));

  metrics_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
    "/damper/comfort_metrics", 10);
  json_pub_ = this->create_publisher<std_msgs::msg::String>(
    "/damper/telemetry_json", 10);

  RCLCPP_INFO(this->get_logger(), "Damper C++ Telemetry Node started.");
}

void DamperTelemetryNode::status_callback(
  const std_msgs::msg::Float32MultiArray::SharedPtr msg)
{
  if (msg->data.size() < 6) {
    return;
  }

  const double current = static_cast<double>(msg->data[0]);
  const double damping = static_cast<double>(msg->data[1]);
  const double lorentz_force = static_cast<double>(msg->data[2]);
  const double accel = static_cast<double>(msg->data[4]);

  accel_window_.push_back(accel);
  if (accel_window_.size() > window_size_) {
    accel_window_.pop_front();
  }

  double sum_sq = 0.0;
  for (double val : accel_window_) {
    sum_sq += val * val;
  }
  const double rms_accel = std::sqrt(sum_sq / static_cast<double>(accel_window_.size()));
  peak_accel_ = std::max(peak_accel_, std::abs(accel));
  const double power_w = current * current * coil_resistance_ohm_;

  std_msgs::msg::Float32MultiArray metrics_msg;
  metrics_msg.data = {
    static_cast<float>(rms_accel),
    static_cast<float>(peak_accel_),
    static_cast<float>(power_w),
    static_cast<float>(damping),
    static_cast<float>(lorentz_force)
  };
  metrics_pub_->publish(metrics_msg);

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4)
      << "{\"rms_accel_mps2\":" << rms_accel
      << ",\"peak_accel_mps2\":" << peak_accel_
      << ",\"coil_power_w\":" << power_w
      << ",\"damping_ns_m\":" << damping << "}";
  std_msgs::msg::String json_msg;
  json_msg.data = oss.str();
  json_pub_->publish(json_msg);
}

}  // namespace gazebo_simulation_suspension_system

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<gazebo_simulation_suspension_system::DamperTelemetryNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
