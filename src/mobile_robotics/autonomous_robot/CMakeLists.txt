cmake_minimum_required(VERSION 3.8)
project(autonomous_robot)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Dependencies
find_package(ament_cmake_python REQUIRED)
find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)

# Install Python nodes
#ament_python_install_package(${PROJECT_NAME})

# Install each node script
install(
  PROGRAMS
    src/camera_node/camera_node.py
    src/vision_preprocessing_node/vision_preprocessing_node.py
    src/object_detection_node/object_detection_node.py
    src/tracking_node/tracking_node.py
    src/semantic_mapping_node/semantic_mapping_node.py
    src/navigation_node/navigation_node.py
    src/motor_control_node/motor_control_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# Install entry points (allows `ros2 run autonomous_robot camera_node`)
# These are registered in setup.cfg as well

# Install launch files
install(
  DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

# Install config files
install(
  DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

# Install models directory
install(
  DIRECTORY models/
  DESTINATION share/${PROJECT_NAME}/models
  OPTIONAL  # Don't fail if empty
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_nodes tests/)
endif()

ament_package()
