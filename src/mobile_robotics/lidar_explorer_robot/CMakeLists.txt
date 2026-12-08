cmake_minimum_required(VERSION 3.8)
project(lidar_explorer_robot)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(xacro REQUIRED)
find_package(robot_state_publisher REQUIRED)

add_executable(autonomous_navigator_node src/autonomous_navigator_node.cpp)
ament_target_dependencies(autonomous_navigator_node rclcpp geometry_msgs nav_msgs sensor_msgs std_msgs)

add_executable(odometry_monitor_node src/odometry_monitor_node.cpp)
ament_target_dependencies(odometry_monitor_node rclcpp geometry_msgs nav_msgs sensor_msgs std_msgs)

install(TARGETS
  autonomous_navigator_node
  odometry_monitor_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch urdf config rviz worlds meshes
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
