# `lidar_explorer_robot`

Merged C++ Gazebo Harmonic autonomous obstacle-avoidance robot combining `gz_ros2_control` (`diff_drive_controller`), GPU LiDAR, RGB camera, IMU, and odometry path/obstacle telemetry *(consolidating the former `explorer_bot` and `explorer_robot` packages)*.

## Nodes & Sensors

- **URDF / Sensors** (`urdf/lidar_explorer_robot.urdf.xacro`, `config/bridge_topics.yaml`, `worlds/obstacles.world`):
  - `gz_ros2_control/GazeboSimSystem` (`diff_drive_controller` + `joint_state_broadcaster`)
  - 180-ray `gpu_lidar` (`/scan`), `320×240` RGB camera (`/camera/image_raw`), `50 Hz` IMU (`/imu`), bridged via `ros_gz_bridge`.
- **`autonomous_navigator_node`** (`src/autonomous_navigator_node.cpp`): 10 Hz front/left/right scan clearance evaluator steering `/cmd_vel` & `/diff_drive_controller/cmd_vel` (`TwistStamped`) and publishing `/explorer/status`.
- **`odometry_monitor_node`** (`src/odometry_monitor_node.cpp`): Integrates traveled distance and minimum LiDAR obstacle clearance into `/explorer/telemetry` and publishes trajectory `nav_msgs/Path` on `/explorer/path`.

## Usage

```bash
# Headless Gazebo simulation + controllers + autonomous navigation
ros2 launch lidar_explorer_robot gazebo.launch.py gui:=false

# Full Gazebo GUI + RViz2 visualization
ros2 launch lidar_explorer_robot gazebo.launch.py gui:=true

# URDF inspection in RViz2
ros2 launch lidar_explorer_robot display.launch.py gui:=true
```
