# ROS 2 Robotics Workspace (`ros2_ws`)

Consolidated ROS 2 **Jazzy** workspace containing **18** deduplicated, verified packages across **4** domains, supporting both live hardware and synthetic/Gazebo/RViz2 simulation modes.

## Repository Layout

### 1. Adaptive Suspension & Camera Digital Twin (`src/adaptive_suspension/` — 4 packages)
| Package | Purpose | Primary Launch |
|---|---|---|
| [`camera_digital_twin`](src/adaptive_suspension/camera_digital_twin/README.md) | 13-node full-frame camera 3D digital twin (`DISOpticalFlow`, every-pixel ray projection, `PointCloud2`, `TRIANGLE_LIST` mesh, occupancy grid, RViz2 + Gazebo Harmonic sync, surface estimation & damping control) | `ros2 launch camera_digital_twin system.launch.py` |
| `semi_active_suspension_system` | 9-node canonical adaptive suspension stack (`fpv_pothole.mp4` / camera / synthetic -> YOLOv8 + optical flow + EKF -> PID controller & HUD) | `ros2 launch semi_active_suspension_system system.launch.py` |
| `gazebo_simulation_suspension_system` | Quarter-car URDF + RViz2 + C++ telemetry damper simulation | `ros2 launch gazebo_simulation_suspension_system damper_simulation_launch.py` |
| `custom_interfaces` | Shared ROS 2 `.msg` interfaces (`FeatureMotion`, `FeatureMotionArray`, `GlobalMotion`, `StabilizationDiagnostics`) | Interface package |

*(Duplicate suspension prototypes removed during workspace cleanup; canonical Final-Year Project code also maintained at `QUaSAr-33/ROS2-Adaptive-Suspension-system`.)*

### 2. Mobile Robotics & Turret Agent (`src/mobile_robotics/` — 4 packages)
| Package | Purpose | Primary Launch |
|---|---|---|
| [`semantic_exploration_robot`](src/mobile_robotics/semantic_exploration_robot/README.md) | Merged SLAM/Nav2 + YOLOv8/blob detection + SORT/HSV ReID tracking + cognitive & world semantic mapping + reactive/frontier navigation + EKF (`36` unit tests) | `ros2 launch semantic_exploration_robot semantic_exploration_robot.launch.py mode:=sim` |
| [`chaos_agent`](src/mobile_robotics/chaos_agent/README.md) | 6-node reactive 2-axis pan/tilt servo turret + dual-flywheel projectile shooter (`yellow_ball` follow, `person` chaos jitter, `red_ball` attack + fire; ESP32/Arduino & RViz2/Gazebo sim) | `ros2 launch chaos_agent system.launch.py mode:=sim synthetic:=true` |
| [`diff_robot`](src/mobile_robotics/diff_robot/README.md) | Differential-drive URDF (`gz_ros2_control` & standalone `mock_components/GenericSystem` in `new.launch.py`), racing track worlds, A\*/RRT\*/pure-pursuit planner scripts | `ros2 launch diff_robot robot.launch.py` / `new.launch.py` |
| [`lidar_explorer_robot`](src/mobile_robotics/lidar_explorer_robot/README.md) | Merged Gazebo Harmonic + `gz_ros2_control` `diff_drive_controller` + GPU LiDAR + RGB camera + IMU + autonomous obstacle avoidance & path telemetry | `ros2 launch lidar_explorer_robot gazebo.launch.py` |

### 3. Ball Balancer (`src/ball_balancer/` — 7 packages)
Modular 2-DOF ball-on-plate control stack ([`ball_balancer/README.md`](src/ball_balancer/README.md)):
- `ball_balancer_msgs`, `ball_balancer_description`, `ball_balancer_detector`, `ball_balancer_estimator`, `ball_balancer_controller`, `ball_balancer_hardware`, `ball_balancer_bringup`
- Launch: `ros2 launch ball_balancer_bringup ball_balancer.launch.py simulation_mode:=true`

### 4. Vision & Tracking Pipelines (`src/vision_and_turret/` — 3 packages)
Detailed reference in [`vision_and_turret/README.md`](src/vision_and_turret/README.md):
- `visual_object_tracker` — 5-node grayscale/CLAHE/Canny/motion preprocessing, feature/color detection, Hungarian tracker & visualization
- `visual_tracking_turret` — 5-node HSV target centroid tracking & 2-axis pan/tilt Arduino stepper turret controller
- `visual_trajectory_predictor` — 6-node color target detection, tracking, 6-state Constant-Acceleration Kalman filter & trajectory prediction

---

## Build & Verification

```bash
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash

# Run unit tests for semantic_exploration_robot
colcon test --packages-select semantic_exploration_robot
colcon test-result --verbose
```

For headless / laptop visualization on XWayland desktops:
```bash
export QT_QPA_PLATFORM=xcb
```
