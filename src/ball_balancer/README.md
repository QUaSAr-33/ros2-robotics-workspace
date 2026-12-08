# Ball Balancer Stack (`ball_balancer`)

Modular 7-package ROS 2 Jazzy vision-based 2-DOF ball-on-plate balancing platform supporting both 2D physics simulation and real V4L2 camera + Arduino/servo serial hardware *(renamed from `ball_and_plate`)*.

## Packages

| Package | Role |
|---|---|
| `ball_balancer_msgs` | Custom `BallState` and `PlateCommand` ROS 2 message definitions |
| `ball_balancer_description` | 2-DOF gimbal plate & ball Xacro/URDF model + `display.launch.py` RViz view |
| `ball_balancer_detector` | HSV red-ball detector (including wrap-around hue `170..180`) + `/ball_plate/debug_image` |
| `ball_balancer_estimator` | Alpha-beta position & velocity filter outputting `BallState` |
| `ball_balancer_controller` | 2D PID plate tilt controller outputting `PlateCommand` & `/joint_states` |
| `ball_balancer_hardware` | 2D rolling-ball physics simulator (`simulation_mode:=true`) or V4L2 webcam + serial servo actuator (`simulation_mode:=false`) + `/ball_plate/hardware_status` |
| `ball_balancer_bringup` | Master closed-loop bringup (`launch/ball_balancer.launch.py`, `config/controller.yaml`) |

## Usage

```bash
# Closed-loop physics simulation mode
ros2 launch ball_balancer_bringup ball_balancer.launch.py simulation_mode:=true

# Real V4L2 camera + serial hardware controller (falls back to dry-run telemetry if serial is unplugged)
ros2 launch ball_balancer_bringup ball_balancer.launch.py simulation_mode:=false serial_enabled:=true
```
