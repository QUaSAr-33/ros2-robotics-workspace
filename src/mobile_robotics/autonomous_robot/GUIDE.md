# 🤖 Autonomous Indoor Exploration & Mapping Robot
## Complete User Guide — From Zero to Running Robot

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [What You Need](#2-what-you-need)
3. [Installation — Step by Step](#3-installation--step-by-step)
4. [Test Without Hardware (Laptop Only)](#4-test-without-hardware-laptop-only)
5. [Running the Full ROS2 Pipeline](#5-running-the-full-ros2-pipeline)
6. [Node-by-Node Explanation](#6-node-by-node-explanation)
7. [Configuration Reference](#7-configuration-reference)
8. [Building the Physical Robot](#8-building-the-physical-robot)
9. [SLAM Setup](#9-slam-setup)
10. [Nav2 Autonomous Navigation](#10-nav2-autonomous-navigation)
11. [Debugging & Troubleshooting](#11-debugging--troubleshooting)
12. [Development Roadmap](#12-development-roadmap)
13. [Stretch Goals](#13-stretch-goals)
14. [Understanding the Architecture](#14-understanding-the-architecture)

---

## 1. Project Overview

This robot **perceives** and **understands** indoor environments. It does not simply move around — it builds a labelled map of what exists and where.

### What It Does

| Capability | How |
|---|---|
| See the environment | Webcam → camera_node |
| Detect motion | MOG2 background subtraction |
| Classify objects | YOLOv8 deep learning |
| Track objects over time | SORT (Kalman + Hungarian) |
| Know where it is | SLAM (slam_toolbox) |
| Build a semantic map | Fuse detections + TF transforms |
| Explore autonomously | Frontier-Based Exploration |
| Drive itself | Nav2 + motor_control_node |
| Active perception | Active vision — look at interesting things |

### Full Node Pipeline

```
webcam/video
     │
     ▼
[camera_node]───────────────► /camera/image_raw
     │
     ▼
[vision_preprocessing_node]──► /vision/preprocessed
     │                          /vision/motion_mask
     │                          /vision/optical_flow
     │                          /vision/edge_map
     ▼
[object_detection_node]──────► /detection/detections
     │  (YOLOv8)                /detection/image_annotated
     ▼
[tracking_node]──────────────► /tracking/tracks
     │  (SORT)                  /tracking/image_annotated
     ▼
[semantic_mapping_node]──────► /semantic_map/objects
     │  (TF2 fusion)            /semantic_map/markers (RViz2)
     │                          /semantic_map/image
     ▼
[navigation_node]────────────► /navigate_to_pose (→ Nav2)
     │  (Frontier exploration)  /navigation/frontier_image
     ▼
[Nav2 stack]─────────────────► /cmd_vel
     │
     ▼
[motor_control_node]─────────► Serial → ESP32 → motors
     │  + [sensor_fusion_node]  /odom  /fused_odom  /tf
     ▼
[active_vision_node]─────────► /active_vision/cmd_vel
```

---

## 2. What You Need

### Software (Required)
- **Ubuntu 22.04 LTS** — the ROS2 Humble target platform
- **ROS2 Humble** — [install guide](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debians.html)
- **Python 3.10+** — comes with Ubuntu 22.04
- **pip3** — `sudo apt install python3-pip`

### Python Packages (auto-installed by setup.sh)
```
opencv-python    ultralytics (YOLOv8)    numpy
scipy            pyserial                PyYAML
pytest
```

### Hardware (Optional — prototype on laptop first)

**Minimal — laptop only:**
- Any laptop with a webcam
- Cost: $0

**Basic robot:**
- Raspberry Pi 4 (4GB) — ~$55
- USB webcam 1080p — ~$15
- L298N motor driver — ~$5
- 2× DC motors with encoders — ~$20
- ESP32 dev board — ~$5
- Differential drive chassis — ~$20
- 3S LiPo 2200mAh + charger — ~$25
- Total: **~$145**

**Better robot:**
- Jetson Nano 4GB — ~$150
- Intel RealSense D435 — ~$180
- RPLIDAR A1 — ~$100
- TB6612FNG motor driver — ~$8
- Total: **~$500**

---

## 3. Installation — Step by Step

### Step 1: Install ROS2 Humble

```bash
# Add ROS2 apt repository
sudo apt install software-properties-common curl
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list

sudo apt update
sudo apt install ros-humble-desktop     # Full desktop install
sudo apt install python3-colcon-common-extensions

# Add to your .bashrc so ROS2 is available in every terminal:
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### Step 2: Clone the Project

```bash
git clone <your-repo-url> ~/autonomous_robot
# OR just unzip the downloaded file:
unzip autonomous_robot.zip -d ~/
cd ~/autonomous_robot
```

### Step 3: Run the Setup Script

```bash
chmod +x scripts/setup.sh
bash scripts/setup.sh
```

This will:
- Install all ROS2 apt packages (cv_bridge, Nav2, slam_toolbox, etc.)
- Install all Python packages via pip
- Create `~/ros2_ws` workspace
- Symlink the project in
- Build with colcon
- Download YOLOv8n.pt model (~6 MB)

**Manual alternative if setup.sh fails:**

```bash
# System packages
sudo apt install -y \
  ros-humble-cv-bridge ros-humble-image-transport \
  ros-humble-nav2-bringup ros-humble-nav2-msgs \
  ros-humble-slam-toolbox ros-humble-tf2-ros \
  ros-humble-tf2-geometry-msgs \
  ros-humble-visualization-msgs ros-humble-rviz2

# Python packages
pip3 install ultralytics opencv-python numpy scipy pyserial PyYAML

# Workspace
mkdir -p ~/ros2_ws/src
ln -sfn ~/autonomous_robot ~/ros2_ws/src/autonomous_robot
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```

### Step 4: Source the Workspace

```bash
source ~/ros2_ws/install/setup.bash

# Add to .bashrc for convenience:
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
```

---

## 4. Test Without Hardware (Laptop Only)

**Start here.** No ROS2 needed — just Python and a webcam.

### Option A: Simulation script (simplest)

```bash
# Webcam
python3 scripts/simulate_pipeline.py

# Video file
python3 scripts/simulate_pipeline.py --source /path/to/video.mp4

# No detection (CV only, faster on slow machines)
python3 scripts/simulate_pipeline.py --no-detection

# Higher confidence threshold
python3 scripts/simulate_pipeline.py --conf 0.6
```

**Controls while running:**
| Key | Action |
|-----|--------|
| Q / ESC | Quit |
| P | Pause / resume |
| S | Save frame to /tmp/robot_capture.jpg |
| M | Cycle display (all / detection / map) |
| + / - | Increase / decrease confidence |

The simulation shows a 4-panel view:
- **Top left**: preprocessed input
- **Top right**: YOLO detections with depth estimates
- **Bottom left**: motion mask + optical flow
- **Bottom right**: top-down semantic map (objects accumulate as detected)

### Option B: Individual node testing (with ROS2)

```bash
# Terminal 1: Camera
ros2 run autonomous_robot camera_node

# Terminal 2: Preprocessing
ros2 run autonomous_robot vision_preprocessing_node

# Terminal 3: Detection
ros2 run autonomous_robot object_detection_node

# Terminal 4: View the result
ros2 run rqt_image_view rqt_image_view /detection/image_annotated
```

---

## 5. Running the Full ROS2 Pipeline

### Simulation mode (no real robot)

```bash
source ~/ros2_ws/install/setup.bash

# Basic launch — webcam + full pipeline
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=sim

# With video file
ros2 launch autonomous_robot autonomous_robot.launch.py \
  mode:=sim video_file:=/home/user/indoor.mp4

# With specific YOLO model
ros2 launch autonomous_robot autonomous_robot.launch.py \
  mode:=sim model_path:=yolov8s.pt confidence:=0.5
```

### Real robot mode

```bash
ros2 launch autonomous_robot autonomous_robot.launch.py \
  mode:=robot serial_port:=/dev/ttyUSB0
```

### Launch with SLAM

```bash
# Terminal 1: main pipeline
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=sim

# Terminal 2: SLAM
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=false

# Terminal 3: RViz2
rviz2 -d ~/autonomous_robot/config/robot.rviz
```

### Launch with Nav2

```bash
# Terminal 1: main pipeline
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=robot

# Terminal 2: SLAM
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=false

# Terminal 3: Nav2
ros2 launch nav2_bringup navigation_launch.py \
  params_file:=~/autonomous_robot/config/nav2_params.yaml

# Terminal 4: RViz2
rviz2 -d ~/autonomous_robot/config/robot.rviz
```

### Monitoring topics

```bash
# List all active topics
ros2 topic list

# Watch detection output
ros2 topic echo /detection/detections

# Watch semantic map
ros2 topic echo /semantic_map/objects

# Check topic frequency
ros2 topic hz /camera/image_raw
ros2 topic hz /detection/image_annotated

# See node graph
rqt_graph

# View any image topic
ros2 run rqt_image_view rqt_image_view /detection/image_annotated
ros2 run rqt_image_view rqt_image_view /vision/optical_flow
ros2 run rqt_image_view rqt_image_view /semantic_map/image
ros2 run rqt_image_view rqt_image_view /navigation/frontier_image
```

---

## 6. Node-by-Node Explanation

### 6.1 camera_node.py

**What it does:** Opens a webcam (or video file / RTSP stream) and publishes frames.

**Key topics published:**
- `/camera/image_raw` — raw BGR frames
- `/camera/image_compressed` — JPEG compressed (lower bandwidth)
- `/camera/camera_info` — pinhole intrinsics (replace with real calibration)

**To test alone:**
```bash
ros2 run autonomous_robot camera_node
ros2 topic hz /camera/image_raw     # should show ~30 Hz
```

**Important parameters:**
```yaml
device_id: 0        # Change to 1, 2 if wrong camera
video_file: ""      # Set a path to use a video instead
width: 640
height: 480
fps: 30
```

---

### 6.2 vision_preprocessing_node.py

**What it does:** Classical OpenCV pipeline. Runs every frame.

**Stages:**
1. `GaussianBlur` — denoise
2. Histogram equalisation (YUV) — handle dark rooms
3. `MOG2` background subtraction → motion mask
4. Morphological open/close → clean the mask
5. Contour detection → region of interest boxes
6. `Farneback` optical flow → motion direction visualization
7. `Canny` edge detection

**To see motion mask:**
```bash
ros2 run rqt_image_view rqt_image_view /vision/motion_mask
```

**Tuning tips:**
- Bright room / lots of motion → increase `learning_rate` to 0.02
- Static camera, subtle motion → decrease to 0.001
- Too many false motion blobs → increase `min_contour_area`

---

### 6.3 object_detection_node.py

**What it does:** Runs YOLOv8 on every preprocessed frame. Detects up to 80 COCO classes.

**Indoor-relevant classes** (filter to these for speed):
```yaml
classes_filter: [0, 39, 41, 56, 57, 58, 59, 60, 62, 63, 67, 72, 73, 75, 76]
# = person, bottle, cup, chair, couch, plant, bed, table, tv, laptop, phone, fridge, book, scissors, vase
```

**Model selection:**
| Model | FPS (CPU) | FPS (GPU) | Accuracy |
|-------|-----------|-----------|----------|
| yolov8n.pt | 8-15 | 60+ | Good |
| yolov8s.pt | 4-8 | 40+ | Better |
| yolov8m.pt | 2-4 | 20+ | Best |

**Depth estimation:** Uses apparent bounding box height + known real-world object height. Rough but useful for semantic mapping at 1-8m.

---

### 6.4 tracking_node.py

**What it does:** SORT (Simple Online and Realtime Tracking). Assigns persistent `track_id` values to detected objects even across frames where they're briefly invisible.

**Algorithm:**
1. Predict all existing track positions with Kalman Filter
2. Build IoU cost matrix between predictions and new detections
3. Solve with Hungarian algorithm → optimal assignment
4. Unmatched detections → new tracks
5. Unmatched tracks → age counter; kill after `max_age` frames
6. Tracks need `min_hits` frames before confirmed

**Why this matters:** Without tracking, the same chair gets a new detection ID every frame. With tracking, `#14` = the chair in the corner, consistently.

---

### 6.5 semantic_mapping_node.py

**What it does:** Builds and maintains a persistent world-frame map of detected objects.

**Key idea:** `Detection (image coords)` + `Robot pose (TF)` → `World coordinates (x, y)` → `SemanticObject`

Objects are **merged** if the same class appears within `merge_dist_m` metres. Position is updated with exponential moving average (alpha=0.3).

**View the 2D map:**
```bash
ros2 run rqt_image_view rqt_image_view /semantic_map/image
```

**View 3D markers in RViz2:**
```
Add → MarkerArray → topic: /semantic_map/markers
```

**Save/load the map across runs:**
```yaml
save_path: "/home/robot/my_semantic_map.json"
```

---

### 6.6 navigation_node.py

**What it does:** Frontier-Based Exploration. A frontier is a boundary between known free space and unknown space on the SLAM map. The robot drives toward frontiers to discover new areas.

**Algorithm:**
1. Receive occupancy grid (`/map` from SLAM)
2. Find free cells adjacent to unknown cells → frontier mask
3. `connectedComponents` to cluster frontier pixels
4. Score clusters: bigger + closer = better
5. Send best cluster centroid as goal to Nav2

**View frontier debug image:**
```bash
ros2 run rqt_image_view rqt_image_view /navigation/frontier_image
```

**Stop condition:** When map coverage reaches `coverage_goal_pct` (default 80%).

---

### 6.7 motor_control_node.py

**What it does:** Converts `/cmd_vel` Twist messages into wheel RPM commands, sends over serial to ESP32, reads encoder feedback, publishes odometry.

**Key math (differential drive):**
```
v_left  = v - ω × (L/2)
v_right = v + ω × (L/2)
rpm     = v_wheel / (2π × r) × 60
```

**Simulation mode** (`simulation_mode: true`): no serial port opened. Still publishes `/odom` using fake encoder feedback. Perfect for laptop testing.

**Real hardware:** Set `simulation_mode: false` and `port: /dev/ttyUSB0`.

---

### 6.8 sensor_fusion_node.py

**What it does:** Extended Kalman Filter fusing wheel odometry + IMU + optional visual odometry into a single best-estimate pose published to `/fused_odom`.

**State vector:** `[px, py, yaw, vx, vy, vyaw]`

**Why:** Wheel odometry drifts on slippery floors. IMU accumulates bias. Vision fails in textureless corridors. Each patches the others' weaknesses.

**To enable:**
```bash
ros2 run autonomous_robot sensor_fusion_node
```

---

### 6.9 active_vision_node.py

**What it does:** Perception drives behavior. Instead of the robot ignoring what it sees, it turns toward interesting things:
- Large motion detected → rotate toward motion centroid
- New high-confidence object → face it for better detection
- Uncertain map object → revisit and re-inspect

**Output:** `/active_vision/cmd_vel` — rotation commands. Combine with Nav2 using a velocity multiplexer.

---

## 7. Configuration Reference

All parameters live in `config/robot_config.yaml`. Override any at launch:

```bash
ros2 launch autonomous_robot autonomous_robot.launch.py \
  confidence:=0.6 model_path:=yolov8s.pt
```

Or override per-node:
```bash
ros2 param set /object_detection_node confidence_min 0.6
ros2 param set /camera_node fps 15
ros2 param set /semantic_mapping_node merge_dist_m 0.5
```

### Key parameters quick reference

| Parameter | Default | When to change |
|---|---|---|
| `camera_node/device_id` | 0 | Wrong camera selected |
| `camera_node/video_file` | "" | Use video file for testing |
| `object_detection_node/model_path` | yolov8n.pt | Better accuracy needed |
| `object_detection_node/confidence_min` | 0.45 | Too many / too few detections |
| `object_detection_node/device` | cpu | cuda:0 on GPU machine |
| `semantic_mapping_node/merge_dist_m` | 1.0 | Adjust for room size |
| `motor_control_node/simulation_mode` | true | Set false on real hardware |
| `motor_control_node/wheel_radius_m` | 0.065 | Measure your actual wheels |
| `motor_control_node/wheelbase_m` | 0.22 | Measure your actual chassis |
| `navigation_node/coverage_goal_pct` | 80.0 | Stop exploring earlier/later |

---

## 8. Building the Physical Robot

### Wiring Diagram

```
Raspberry Pi 4 / Jetson Nano
├── GPIO USB → ESP32 (motor controller)
├── USB → Webcam
└── Power: 5V 3A BEC from LiPo

ESP32
├── GPIO25/26/27 → L298N Left motor IN1, IN2, ENA
├── GPIO14/12/13 → L298N Right motor IN3, IN4, ENB
├── GPIO34/35    → Left encoder A/B (interrupt)
├── GPIO36/39    → Right encoder A/B (interrupt)
└── GPIO32       → Battery voltage divider

L298N Motor Driver
├── OUT1/OUT2 → Left motor
├── OUT3/OUT4 → Right motor
├── 12V       → LiPo 3S (11.1V)
└── 5V out    → ESP32 Vin
```

### ESP32 Firmware Setup

1. Install Arduino IDE + ESP32 board support:
```
File → Preferences → Additional Board Manager URLs:
  https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
Tools → Board Manager → search "esp32" → Install
```

2. Open `firmware/esp32_motor_controller/esp32_motor_controller.ino`

3. Select: `Tools → Board → ESP32 Dev Module`

4. Upload with ESP32 connected via USB

5. Test in Serial Monitor (115200 baud):
```
Type: L50 R50    → both motors forward at 50 RPM
Type: STOP       → emergency stop
Type: PING       → should reply PONG
```

6. Find the serial port:
```bash
ls /dev/ttyUSB*    # Linux
# Usually /dev/ttyUSB0
```

### Calibrating Your Robot

**Wheel radius:** Measure with calipers. Update `wheel_radius_m` in config.

**Wheelbase:** Measure centre-to-centre distance between wheels. Update `wheelbase_m`.

**Encoder ticks per rev:** Count manually by rotating wheel exactly once and watching `E` output from ESP32. Update `ticks_per_rev`.

**Straight-line test:**
```bash
ros2 topic pub /cmd_vel geometry_msgs/Twist \
  "{linear: {x: 0.2}, angular: {z: 0.0}}" --once
```
Robot should go straight. If it curves, adjust the PI gains in ESP32 firmware.

**Rotation test:**
```bash
ros2 topic pub /cmd_vel geometry_msgs/Twist \
  "{linear: {x: 0.0}, angular: {z: 0.5}}" --once
```
Robot should rotate in place.

---

## 9. SLAM Setup

### slam_toolbox (recommended — works with webcam only)

```bash
# Install
sudo apt install ros-humble-slam-toolbox

# Launch alongside robot
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=false

# Save the map when done exploring
ros2 run nav2_map_server map_saver_cli -f ~/my_map
# Creates ~/my_map.pgm + ~/my_map.yaml
```

**Required:** The robot must publish `base_link` → `odom` transform (done by motor_control_node) and `/scan` (if using LIDAR) or configure visual SLAM mode.

### RTAB-Map (better — needs depth camera or stereo)

```bash
sudo apt install ros-humble-rtabmap-ros

# With RealSense D435
ros2 launch rtabmap_launch rtabmap.launch.py \
  rgb_topic:=/camera/color/image_raw \
  depth_topic:=/camera/depth/image_rect_raw \
  camera_info_topic:=/camera/color/camera_info \
  frame_id:=base_link \
  approx_sync:=true

# With webcam only (monocular SLAM — less accurate)
ros2 launch rtabmap_launch rtabmap.launch.py \
  mono:=true \
  left_image_topic:=/camera/image_raw \
  left_camera_info_topic:=/camera/camera_info
```

### ORB-SLAM3 (best accuracy — harder to set up)

```bash
# Clone and build (takes ~20 minutes)
cd ~/ros2_ws/src
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
# Follow ORB-SLAM3 ROS2 wrapper instructions at:
# https://github.com/zang09/ORB-SLAM3-ROS2-wrapper
```

---

## 10. Nav2 Autonomous Navigation

### Basic navigation after SLAM

```bash
# Terminal 1: full pipeline
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=robot

# Terminal 2: SLAM
ros2 launch slam_toolbox online_async_launch.py

# Terminal 3: Nav2
ros2 launch nav2_bringup navigation_launch.py \
  params_file:=~/autonomous_robot/config/nav2_params.yaml

# Terminal 4: RViz2
rviz2 -d ~/autonomous_robot/config/robot.rviz
```

In RViz2:
- Click "2D Nav Goal" → click destination on map
- Robot plans path and navigates

### Autonomous exploration

The `navigation_node` automatically sends Nav2 goals. Just launch everything and watch it explore.

```bash
# Monitor exploration progress
ros2 topic echo /navigation/status

# See frontier image
ros2 run rqt_image_view rqt_image_view /navigation/frontier_image
```

### Manual teleoperation

```bash
# Install keyboard teleop
sudo apt install ros-humble-teleop-twist-keyboard

# Run
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args --remap cmd_vel:=/cmd_vel
```

Use WASD keys to drive. Stop exploration when doing this.

---

## 11. Debugging & Troubleshooting

### Camera doesn't open

```bash
# List cameras
ls /dev/video*
v4l2-ctl --list-devices

# Try different device
ros2 param set /camera_node device_id 1

# Test camera directly
python3 -c "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened())"
```

### YOLO too slow

```bash
# Use smaller model
ros2 param set /object_detection_node model_path yolov8n.pt

# Reduce resolution
ros2 param set /camera_node width 320
ros2 param set /camera_node height 240

# Filter to fewer classes
ros2 param set /object_detection_node classes_filter "[0, 56, 60]"

# Check CPU usage
htop
```

### No /tf transform found

```bash
# Check TF tree
ros2 run tf2_tools view_frames.py
# Opens a PDF showing the transform tree

# Watch transforms
ros2 topic echo /tf

# Common issue: motor_control_node not running
ros2 node list | grep motor
```

### SLAM map not building

```bash
# Check if /odom is publishing
ros2 topic hz /odom

# Check if slam_toolbox is receiving odom
ros2 topic echo /slam_toolbox/graph_visualization

# Check TF: must have odom → base_link
ros2 run tf2_ros tf2_echo odom base_link
```

### Robot drives wrong direction

```bash
# Check encoder signs: drive forward and watch ticks
# In ESP32 serial monitor, ticks should both increase
# If one decreases, swap motor wires or negate in firmware

# Verify odometry direction
ros2 topic echo /odom
# drive forward: pose.pose.position.x should increase
```

### Out of memory during detection

```bash
# Use nano model
ros2 param set /object_detection_node model_path yolov8n.pt

# Limit detection queue
ros2 param set /object_detection_node max_det 20

# On Raspberry Pi — use CPU only (default)
# Do NOT try to use GPU on RPi — no CUDA support
```

### Node crashes on startup

```bash
# Check logs
ros2 launch autonomous_robot autonomous_robot.launch.py 2>&1 | tee /tmp/robot.log

# Check individual node
ros2 run autonomous_robot object_detection_node --ros-args --log-level DEBUG

# Common: ultralytics not installed
pip3 install ultralytics

# Common: cv_bridge version mismatch
sudo apt install --reinstall ros-humble-cv-bridge
```

---

## 12. Development Roadmap

Work through these phases in order. Each builds on the last.

### Phase 1 — Camera + Visualization (Day 1)

**Goal:** Get a video feed into ROS2 and see it.

```bash
ros2 run autonomous_robot camera_node
ros2 run rqt_image_view rqt_image_view /camera/image_raw
```

**Learn:** How ROS2 publishers/subscribers work. What `ros2 topic list` and `ros2 topic echo` do.

---

### Phase 2 — Classical CV (Days 2-3)

**Goal:** Add the preprocessing node. Watch motion detection and optical flow.

```bash
ros2 run autonomous_robot vision_preprocessing_node
ros2 run rqt_image_view rqt_image_view /vision/motion_mask
ros2 run rqt_image_view rqt_image_view /vision/optical_flow
```

**Experiment:** Wave your hand. See the motion mask light up. Walk across frame. Watch optical flow show direction.

**Learn:** MOG2, Farneback, Canny. The OpenCV pipeline. How to tune parameters.

---

### Phase 3 — YOLO Detection (Days 4-6)

**Goal:** Real-time object detection running in ROS2.

```bash
ros2 run autonomous_robot object_detection_node
ros2 run rqt_image_view rqt_image_view /detection/image_annotated
```

**Challenges you'll hit:**
- FPS is low → use yolov8n, reduce resolution
- Wrong classes detected → tune confidence, add classes_filter
- Detection unstable → lower confidence, it's okay to have more detections

---

### Phase 4 — Tracking (Days 7-9)

**Goal:** Stable track IDs that persist across frames.

```bash
ros2 run autonomous_robot tracking_node
ros2 run rqt_image_view rqt_image_view /tracking/image_annotated
```

**Look for:** ID switches (track changes ID) and track loss (ID disappears then reappears with new ID). These are the core MOT challenges.

**Tune:** Reduce `iou_threshold` if too many ID switches. Reduce `max_age` if ghost tracks persist.

---

### Phase 5 — SLAM (Days 10-14)

**Goal:** A live 2D map that builds as you move.

```bash
ros2 launch slam_toolbox online_async_launch.py
rviz2
# Add: Map → /map
# Add: TF
# Drive the robot (or hold the laptop and walk)
```

**Challenges you'll hit:**
- Loop closure failures — SLAM jumps when it revisits an area
- TF tree errors — usually motor_control_node not running
- Map drifts — normal for wheel-only odometry, much better with IMU

---

### Phase 6 — Semantic Map (Days 15-18)

**Goal:** "Chair at (2.1, 1.4m)" appearing on the map.

```bash
ros2 run autonomous_robot semantic_mapping_node
ros2 run rqt_image_view rqt_image_view /semantic_map/image
# In RViz2: Add MarkerArray → /semantic_map/markers
```

**Cool moment:** Walk around a room, come back. The semantic map persists and shows everything you've seen.

---

### Phase 7 — Autonomous Exploration (Days 19-24)

**Goal:** Robot drives itself around, building the map.

This requires real hardware or a ROS2 simulation (Gazebo).

```bash
# Full stack
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=robot
ros2 launch slam_toolbox online_async_launch.py
ros2 launch nav2_bringup navigation_launch.py \
  params_file:=~/autonomous_robot/config/nav2_params.yaml
ros2 run autonomous_robot navigation_node
```

Watch the frontier image — see it drive to blue dots, discover new areas, add objects to the semantic map.

---

### Phase 8 — Hardware Hardening (Days 25+)

**Goal:** Reliable operation in the real world.

Things you'll need to fix:
- Wheel slip on different floor surfaces → tune PI gains
- SLAM losing localization → add IMU, tune slam_toolbox params
- Detection misses → better lighting, tune confidence
- CPU overload on Pi → reduce FPS, smaller YOLO model
- Battery monitoring → use ESP32 `read_battery_mv()`

---

## 13. Stretch Goals

### Voice Commands

```bash
pip3 install openai-whisper

# Node: microphone → Whisper → intent → Nav2 goal
# "Go to the chair" → query semantic map for nearest chair → navigate there
```

### Human Following

Modify `tracking_node` to publish the position of `class_id=0` (person) tracks.
Add a following controller that keeps the person centered at a set distance.

### Multi-Robot Exploration

Run two robots sharing the same DDS network. They can subscribe to each other's `/semantic_map/objects` and merge maps, avoiding exploring the same frontiers.

### 3D Reconstruction

With a depth camera:
```bash
ros2 launch rtabmap_launch rtabmap.launch.py
# RTAB-Map builds a 3D point cloud you can export as .ply or .pcd
```

### Anomaly Detection

Train a small autoencoder on "normal" room scenes. Flag frames with high reconstruction error as anomalous. Publish as `/anomalies/image`.

### Web Dashboard

Use `roslibjs` to expose ROS2 topics over WebSocket. Build a React dashboard showing live camera feed, semantic map, robot status — accessible from any browser.

---

## 14. Understanding the Architecture

### Why ROS2?

ROS2 is a **distributed publish-subscribe middleware**. Each node is an independent process. They communicate via:
- **Topics**: one-to-many streaming (camera frames, detections)
- **Services**: request-response (query semantic map)
- **Actions**: long-running tasks with feedback (navigate to goal)

This means:
- You can kill and restart any node without restarting everything
- Nodes can run on different machines (Pi + laptop)
- You can record all topics with `ros2 bag record -a` and replay them for debugging

### Why the pipeline is designed this way

```
camera_node → vision_preprocessing_node → object_detection_node
```

Each node does one thing. This lets you:
- Swap the camera node for a depth camera node — downstream unchanged
- Replace YOLO with a custom model — upstream unchanged
- Test preprocessing without detection running

### Real engineering problems you'll encounter

| Problem | What causes it | How to debug |
|---|---|---|
| Dropped frames | Detection too slow | `ros2 topic hz /detection/image_annotated` |
| Transform errors | TF tree incomplete | `ros2 run tf2_tools view_frames.py` |
| ID switches in tracking | IoU threshold too high | Lower `iou_threshold` |
| SLAM drift | Wheel slip / no loop closure | Add IMU or LIDAR |
| Semantic map wrong positions | TF calibration error | Check camera extrinsics |
| Nav2 planner failing | Costmap not built | Check `/map` is publishing |
| CPU bottleneck on Pi | Too many nodes | Profile with `top`, reduce FPS |

These are **real robotics problems**. Solving them is the education.

---

## Quick Reference Card

```bash
# ── Setup ─────────────────────────────────────────────────────
bash scripts/setup.sh              # One-time setup
source ~/ros2_ws/install/setup.bash # Source workspace

# ── Simulate (no hardware) ────────────────────────────────────
python3 scripts/simulate_pipeline.py                # Webcam
python3 scripts/simulate_pipeline.py --source video.mp4

# ── ROS2 full launch ─────────────────────────────────────────
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=sim
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=robot

# ── Monitoring ────────────────────────────────────────────────
ros2 topic list
ros2 topic hz /camera/image_raw
ros2 topic echo /detection/detections
ros2 run rqt_image_view rqt_image_view /detection/image_annotated
rqt_graph
rviz2 -d ~/autonomous_robot/config/robot.rviz

# ── SLAM ──────────────────────────────────────────────────────
ros2 launch slam_toolbox online_async_launch.py
ros2 run nav2_map_server map_saver_cli -f ~/my_map

# ── Nav2 ──────────────────────────────────────────────────────
ros2 launch nav2_bringup navigation_launch.py \
  params_file:=~/autonomous_robot/config/nav2_params.yaml

# ── Tests ─────────────────────────────────────────────────────
pytest tests/ -v

# ── Params ────────────────────────────────────────────────────
ros2 param set /object_detection_node confidence_min 0.6
ros2 param set /camera_node fps 15

# ── Record & replay ───────────────────────────────────────────
ros2 bag record -a -o ~/robot_session
ros2 bag play ~/robot_session
```

---

*Built with ROS2 Humble · OpenCV · YOLOv8 · SLAM · Nav2*
*Apache 2.0 License*
