#ifndef GAZEBO_SIMULATION_SUSPENSION_SYSTEM__DAMPER_TELEMETRY_NODE_HPP_
#define GAZEBO_SIMULATION_SUSPENSION_SYSTEM__DAMPER_TELEMETRY_NODE_HPP_

#include <deque>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/string.hpp"

namespace gazebo_simulation_suspension_system
{

class DamperTelemetryNode : public rclcpp::Node
{
public:
  DamperTelemetryNode();

private:
  void status_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg);

  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr status_sub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr metrics_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr json_pub_;

  std::deque<double> accel_window_;
  double coil_resistance_ohm_;
  std::size_t window_size_;
  double peak_accel_;
};

}  // namespace gazebo_simulation_suspension_system

#endif  // GAZEBO_SIMULATION_SUSPENSION_SYSTEM__DAMPER_TELEMETRY_NODE_HPP_
