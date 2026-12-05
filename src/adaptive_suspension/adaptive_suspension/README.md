# Adaptive Suspension System — ROS2 Jazzy (Pop!_OS)

A real-deployment ROS2 package for adaptive damper control using computer vision,
optical flow speed estimation, look-ahead predetection, and a PID controller.

---

## System Architecture

```
/dev/video0 (PC camera)
       │
  [camera_node]  ──────────────────────────────────────────────────────────┐
       │ /suspension/camera/raw                                             │
       ▼                                                                    │
  [road_profile_node]                                                       │
       │ /suspension/road/bumps        ──► [predetection_node]             │
       │ /suspension/road/profile          (queues bumps + calculates      │
       │ /suspension/road/roughness         arrival time = d/v)            │
       │ /suspension/camera/annotated       │                               │
       │                                    │ /suspension/control/          │
       │                              predetection                         │
       ▼                                    │                               │
  [vehicle_speed_node]                      ▼                               │
  (optical flow from                   [pid_controller_node]               │
   camera frames)                           │ /suspension/control/damping  │
       │ /suspension/vehicle/speed_mps      │ /suspension/control/pid_debug│
       └────────────────────────────────────┘                               │
                                            │                               │
                                            ▼                               │
                                    [serial_output_node]                   │
                                    → /dev/ttyUSB0  (CSV/JSON)             │
                                    → /tmp/suspension_output.csv            │
                                                                            │
  [visualization_node] ◄──────────────────────────────────────────────────┘
  (Dashboard: camera | road profile | speed graph | damping graph | PID)
```

---

## Hardware Setup

### Camera mounting
- Mount camera **50 cm above tyre contact patch**
- Tilt camera **downward ~45°** so the region 50 cm ahead of the tyre is visible
- The ROI (bottom ~35% of frame) covers the road scan zone
- Connect to PC via USB

### Serial output
- Connect Arduino/STM32/ESP32 to PC via USB → `/dev/ttyUSB0`
- Output CSV format: `timestamp,damping,speed_mps,bump_count,bump_severity,bump_distance_m,pid_output,road_roughness`
- Change `/dev/ttyUSB0` in `config/params.yaml` → `serial_output_node.ros__parameters.port`

---

## Installation

### 1. Install ROS2 Jazzy dependencies

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-rclpy \
  ros-jazzy-sensor-msgs \
  ros-jazzy-std-msgs \
  ros-jazzy-cv-bridge \
  ros-jazzy-image-transport \
  python3-opencv \
  python3-numpy

pip install pyserial --break-system-packages
```

### 2. Build the workspace

```bash
cd ~/adaptive_suspension_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select adaptive_suspension
source install/setup.bash
```

### 3. Grant serial port access (once)

```bash
sudo usermod -aG dialout $USER
# Log out and back in, or:
sudo chmod 666 /dev/ttyUSB0
```

---

## Running

### Full system

```bash
ros2 launch adaptive_suspension adaptive_suspension.launch.py
```

With overrides:
```bash
# Different camera index
ros2 launch adaptive_suspension adaptive_suspension.launch.py camera_index:=2

# Manual speed mode (no optical flow, useful for stationary testing)
ros2 launch adaptive_suspension adaptive_suspension.launch.py method:=manual manual_speed_mps:=10.0

# Different serial port
ros2 launch adaptive_suspension adaptive_suspension.launch.py serial_port:=/dev/ttyACM0
```

### Debug mode (camera + CV + visualization only)

```bash
ros2 launch adaptive_suspension debug.launch.py
```

### Individual nodes (for debugging)

```bash
# Terminal 1 — camera
ros2 run adaptive_suspension camera_node

# Terminal 2 — road profile
ros2 run adaptive_suspension road_profile_node

# Terminal 3 — speed
ros2 run adaptive_suspension vehicle_speed_node

# Terminal 4 — predetection
ros2 run adaptive_suspension predetection_node

# Terminal 5 — PID
ros2 run adaptive_suspension pid_controller_node

# Terminal 6 — serial output
ros2 run adaptive_suspension serial_output_node

# Terminal 7 — visualization
ros2 run adaptive_suspension visualization_node
```

---

## Calibration

### 1. Camera geometry calibration

**pixels_per_meter** is the most critical parameter.

1. Place an object of known size (e.g. 30 cm ruler) on the road in the camera's ROI
2. Run debug launch, observe the road profile panel
3. Count pixels the object spans
4. Set `pixels_per_meter = pixels / real_size_in_meters`

```yaml
# In config/params.yaml:
road_profile_node:
  ros__parameters:
    pixels_per_meter: 200.0   # adjust this
```

### 2. Camera intrinsics (optional but recommended)

```bash
# Install calibration tool
sudo apt install ros-jazzy-camera-calibration

# Run calibration with a checkerboard (print one from opencv)
ros2 run camera_calibration cameracalibrator \
  --size 9x6 --square 0.025 \
  --ros-args -r image:=/suspension/camera/raw

# Copy fx, fy, cx, cy, k1, k2, p1, p2 values into config/params.yaml
```

### 3. PID tuning

Start with defaults, then tune using the visualization dashboard's PID panel:

```yaml
pid_controller_node:
  ros__parameters:
    kp: 1.8      # Increase if damping is too slow to respond
    ki: 0.12     # Increase if steady-state error remains
    kd: 0.35     # Increase if response oscillates
    damping_min: 500.0    # Your hardware's minimum damping (Ns/m)
    damping_max: 5000.0   # Your hardware's maximum damping (Ns/m)
    damping_default: 1500.0  # Flat road baseline
```

### 4. Bump detection sensitivity

```yaml
road_profile_node:
  ros__parameters:
    bump_height_threshold_px: 8    # Lower = more sensitive (more false positives)
    bump_min_width_px: 10          # Ignore bumps narrower than this
    edge_canny_low: 50             # Lower = more edges detected
    edge_canny_high: 150
```

---

## Monitoring Topics

```bash
# Watch damping output in real time
ros2 topic echo /suspension/control/damping

# Watch serial CSV packets
ros2 topic echo /suspension/output/serial_packet

# Watch detected bumps
ros2 topic echo /suspension/road/bumps

# Watch predetection events
ros2 topic echo /suspension/control/predetection

# Check topic frequencies
ros2 topic hz /suspension/camera/raw
ros2 topic hz /suspension/control/damping

# rqt_graph for architecture visualization
rqt_graph
```

---

## Serial Packet Format

Default CSV output at 50 Hz (configurable):
```
1712571234.1234,1850.00,8.2345,2,3,0.1500,1923.40,0.2341
timestamp      ,damping,speed ,bc,bs,dist  ,pid_out,roughness
```

Fields:
| Field | Unit | Description |
|-------|------|-------------|
| timestamp | Unix epoch (s) | Packet time |
| damping | Ns/m | Target damping coefficient |
| speed_mps | m/s | Vehicle speed |
| bump_count | — | Number of bumps in current scan |
| bump_severity | 0–3 | 0=smooth, 1=minor, 2=moderate, 3=severe |
| bump_distance_m | m | Lateral offset of worst bump from centre |
| pid_output | Ns/m | Raw PID output (pre-multiplier) |
| road_roughness | 0–1 | Normalized roughness index |

Switch to JSON:
```yaml
serial_output_node:
  ros__parameters:
    output_format: json   # csv | json | binary
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Cannot open camera at index 0` | Check `ls /dev/video*`, try `camera_index: 1` |
| `cv_bridge not found` | `sudo apt install ros-jazzy-cv-bridge` |
| No bumps detected | Lower `bump_height_threshold_px`, check lighting/contrast |
| Speed always 0 | Road texture may be low; switch to `method: manual` |
| Serial port error | Check port name, run `sudo chmod 666 /dev/ttyUSB0` |
| Visualization lag | Lower `fps` param in camera_node, or reduce `graph_history` |
| False bump positives | Increase `bump_height_threshold_px` and `bump_min_width_px` |

---

## File Structure

```
adaptive_suspension_ws/
└── src/
    └── adaptive_suspension/
        ├── package.xml
        ├── setup.py
        ├── config/
        │   └── params.yaml          ← All tunable parameters
        ├── launch/
        │   ├── adaptive_suspension.launch.py   ← Full system
        │   └── debug.launch.py                 ← CV debug only
        └── adaptive_suspension/
            ├── __init__.py
            ├── topics.py            ← Topic names + serialization helpers
            ├── camera_node.py       ← Webcam capture + lens undistortion
            ├── road_profile_node.py ← CV bump detection + road profile
            ├── vehicle_speed_node.py ← Optical flow speed estimation
            ├── predetection_node.py ← Look-ahead timing / bump queue
            ├── pid_controller_node.py ← PID damping control
            ├── serial_output_node.py  ← Serial/CSV output to hardware
            └── visualization_node.py  ← Live OpenCV dashboard
```
