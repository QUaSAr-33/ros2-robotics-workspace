# Semantic Exploration & Mapping Robot (`semantic_exploration_robot`)

Consolidated ROS 2 Jazzy autonomous indoor exploration and semantic mapping stack combining the full V2 SLAM/Nav2 + EKF + ESP32 firmware architecture with live V1 `vision_msgs/Detection2DArray` tracking, cognitive scene memory, and vision-reactive exploration fallback *(merged from `autonomous_robot` and `autonomous_indoor_exploration_and_mapping_robot`)*.

## Pipeline Architecture

| Node | Inputs | Outputs | Capabilities |
|---|---|---|---|
| `camera_node` | V4L2 / RTSP / Video / Synthetic | `/camera/image_raw`, `/camera/image_gray`, `/camera/image_compressed`, `/camera/camera_info` | Multi-source camera capture + perspective corridor/obstacle synthetic fallback |
| `vision_preprocessing_node` | `/camera/image_raw` | `/vision/preprocessed`, `/vision/motion_mask`, `/vision/optical_flow`, `/vision/edge_map`, `/vision/roi_candidates` | Gaussian/bilateral denoise, CLAHE, MOG2 background subtraction, Farneback optical flow, Canny edges |
| `object_detection_node` | `/vision/preprocessed` | `/vision/detections`, `/detection/image_annotated`, `/vision/debug/detections` | YOLOv8 inference (`yolov8n.pt`) with monocular pinhole depth estimation + HSV obstacle fallback |
| `tracking_node` | `/vision/detections`, `/camera/image_raw` | `/vision/tracks`, `/tracking/image_annotated`, `/vision/debug/tracks` | 7-state `BBoxKalman` + Hungarian IoU & HSV histogram ReID assignment |
| `semantic_mapping_node` | `/vision/tracks`, `/tf` | `/semantic_map/markers`, `/semantic_map/image`, `/semantic/summary`, `/semantic/debug` | World-frame EMA object merging + short-term cognitive scene memory (`region`, `motion_state`, `approach_state`, anomalies) |
| `navigation_node` | `/map`, `/semantic/summary` | `/navigation/frontier_image`, `/navigation/cmd`, `/cmd_vel`, `/navigation/debug` | Frontier-Based Exploration (`slam_toolbox` + `nav2_bringup` when `use_slam:=true`) with vision-reactive `BehaviorState` FSM fallback |
| `motor_control_node` | `/cmd_vel`, `/teleop/cmd_vel`, `/hardware/status` | `/motor/left_rpm`, `/motor/right_rpm`, `/hardware/motor_effort`, `/odom`, `/tf` | Differential-drive inverse kinematics, accel ramp limiting, watchdog, ESP32 serial `"L<rpm> R<rpm>\n"` or physics sim |
| `sensor_fusion_node` | `/odom`, `/imu/data`, `/vo/odom` | `/fused_odom` | 6-DOF Extended Kalman Filter (`RobotEKF`) |
| `active_vision_node` | Detections / Motion Mask | `/cmd_vel`, `/active_vision/target_image` | Standalone active visual attention controller |

## Quick Start

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select semantic_exploration_robot
source install/setup.bash

# Simulation mode with synthetic camera + vision-reactive FSM + EKF (no hardware needed)
ros2 launch semantic_exploration_robot semantic_exploration_robot.launch.py mode:=sim synthetic:=true gui:=true

# Enable full slam_toolbox + Nav2 stack
ros2 launch semantic_exploration_robot semantic_exploration_robot.launch.py mode:=sim use_slam:=true gui:=true

# Real robot hardware over ESP32 serial
ros2 launch semantic_exploration_robot semantic_exploration_robot.launch.py mode:=robot serial_port:=/dev/ttyUSB0

# Run unit tests (36 tests)
colcon test --packages-select semantic_exploration_robot
colcon test-result --verbose
```

Additional developer notes, ESP32 motor firmware (`firmware/esp32_motor_controller/`), and system guide live in [`GUIDE.md`](GUIDE.md).
