# `chaos_agent`

Reactive 2-axis pan/tilt servo turret with a **dual-flywheel + servo pusher** projectile shooter supporting both real ESP32/Arduino hardware and RViz2/Gazebo Harmonic simulation.

## Target Behaviors

| Detected Target | Priority | Behavior State | Turret & Shooter Action |
|---|---|---|---|
| `red_ball` | 3 (Highest) | `ATTACK_RED` | Fast precision pan/tilt lock, spins up flywheels, triggers pusher servo to fire projectiles |
| `person` | 2 | `CHAOS_WEIRD` | Erratic multi-frequency pan/tilt oscillations, head-snap feints, flywheel tease flashes (**firing disabled**) |
| `yellow_ball` | 1 | `FOLLOW_YELLOW` | Smooth closed-loop proportional servo tracking |
| None | 0 | `SCAN_IDLE` | Sinusoidal patrol sweep centered at `(90°, 90°)` |

## Hardware & Firmware

- Firmware sketch: [`firmware/chaos_turret_esp32/chaos_turret_esp32.ino`](firmware/chaos_turret_esp32/chaos_turret_esp32.ino) (supports `ESP32Servo` on GPIO `18/19/21/22` and Arduino AVR `Servo.h` on pins `9/10/6/5`).
- Serial protocol @ `115200` baud: `P<pan_deg> T<tilt_deg> F<0|1> S<0|1> B<0..3>\n`.

## ROS 2 Nodes (`launch/system.launch.py`)

1. `camera_node` — Live V4L2/HTTP/video stream or 3-phase synthetic test cycle (`yellow_ball` -> `red_ball` -> humanoid `person`) on `/camera/image_raw`.
2. `perception_node` — YOLOv8n (`person`) + HSV color detection (`red_ball`, `yellow_ball`, plus synthetic person proxy only when `synthetic:=true`) publishing `/detections` and `/data`.
3. `tracking_node` — Nearest-neighbor target association & velocity smoothing (`/tracked_targets`).
4. `brain_node` — 20 Hz target-reactive FSM (`/brain/decision`).
5. `control_node` — Servo angle + flywheel/shot trigger controller (`/turret/command`, `/turret/pan_cmd`, `/turret/tilt_cmd`, `/turret/fire`).
6. `action_node` — ESP32/Arduino serial driver (`mode:=hardware`) or ballistic projectile + servo simulator (`mode:=sim`), publishing `/joint_states`, `/turret/projectiles`, `/turret/hud_image`, `/turret/status`, and optional Gazebo pose sync (`use_gz:=true`).

## Usage

```bash
# Synthetic full-FSM demo in RViz2 simulation
ros2 launch chaos_agent system.launch.py mode:=sim synthetic:=true gui:=true

# Real webcam + Gazebo Harmonic 3D range
ros2 launch chaos_agent system.launch.py mode:=sim synthetic:=false use_gz:=true gui:=true

# Real ESP32/Arduino hardware turret + live webcam
ros2 launch chaos_agent system.launch.py mode:=hardware serial_port:=/dev/ttyUSB0 synthetic:=false
```
