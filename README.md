# ROS 2 Robotics Workspace (`ros2_ws`)

Consolidated ROS 2 Jazzy workspace containing 18 verified packages across 5 domains:

- `src/adaptive_suspension/`: `adaptive_suspension`, `semi_active_suspension_system`, `gazebo_simulation_suspension_system`, `a_s_system`, `adaptive_system`, `suspension_system`, `custom_interfaces`
- `src/mobile_robotics/`: `autonomous_robot`, `autonomous_indoor_exploration_and_mapping_robot`, `chaos_agent`, `diff_robot` *(adapted from upstream `gurselturkeri/ros2_diff_drive_robot`)*, `explorer_bot`, `explorer_robot`
- `src/ball_and_plate/`: `ball_detector`, `ball_plate_msgs`
- `src/vision_and_turret/`: `advanced_vision_pipeline`, `vision_turret`
- `src/learning_demos/`: `test2`

## Build & Test
```bash
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
colcon test --packages-select autonomous_robot
```
