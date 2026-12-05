# 🤖 Autonomous Indoor Exploration & Mapping Robot

A production-grade ROS2 robot that **perceives**, **understands**, and **maps** indoor environments in real time — combining classical computer vision, deep learning, SLAM, and autonomous navigation into a single coherent system.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ROS2 Node Graph                             │
├─────────────┬──────────────────────────────────────────────────────┤
│  Sensor     │  camera_node                                          │
│  Layer      │    /camera/image_raw  /camera/image_compressed        │
│             │    /camera/camera_info                                │
├─────────────┼──────────────────────────────────────────────────────┤
│  CV         │  vision_preprocessing_node                            │
│  Pipeline   │    MOG2 background subtraction                        │
│             │    Dense optical flow (Farneback)                     │
│             │    Canny edge detection                               │
│             │    ROI candidate extraction                           │
├─────────────┼──────────────────────────────────────────────────────┤
│  Perception │  object_detection_node  ← YOLOv8                     │
│             │    /detection/image_annotated                         │
│             │    /detection/detections  (DetectionArray)            │
├─────────────┼──────────────────────────────────────────────────────┤
│  Tracking   │  tracking_node  ← SORT (Kalman + Hungarian)          │
│             │    /tracking/tracks                                   │
│             │    /tracking/image_annotated                          │
├─────────────┼──────────────────────────────────────────────────────┤
│  Mapping    │  semantic_mapping_node                                │
│             │    World-frame object fusion                          │
│             │    /semantic_map/objects  /semantic_map/markers       │
│             │    /semantic_map/image    (top-down 2D render)        │
├─────────────┼──────────────────────────────────────────────────────┤
│  SLAM       │  slam_toolbox  (external package)                     │
│             │    /map  /tf (map→odom→base_link)                     │
├─────────────┼──────────────────────────────────────────────────────┤
│  Navigation │  navigation_node  ← Frontier-Based Exploration        │
│             │    Frontier detection → Nav2 goals                    │
│             │    /navigation/frontier_image                         │
│  Nav2       │  nav2_bringup  (external package)                     │
│             │    /cmd_vel  /navigate_to_pose (action)               │
├─────────────┼──────────────────────────────────────────────────────┤
│  Actuator   │  motor_control_node                                   │
│             │    Diff-drive kinematics                              │
│             │    Odometry integration + TF broadcast                │
│             │    Serial → ESP32 / Arduino                           │
└─────────────┴──────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Ubuntu 22.04
- ROS2 Humble
- Python 3.10+
- Webcam or video file

### 1. Clone & Setup

```bash
git clone <your-repo> autonomous_robot
cd autonomous_robot
bash scripts/setup.sh
```

### 2. Source & Launch

```bash
source ~/ros2_ws/install/setup.bash

# Laptop simulation (webcam, no hardware)
ros2 launch autonomous_robot autonomous_robot.launch.py mode:=sim

# Test with video file
ros2 launch autonomous_robot autonomous_robot.launch.py \
  mode:=sim video_file:=/path/to/indoor_video.mp4

# Full robot
ros2 launch autonomous_robot autonomous_robot.launch.py \
  mode:=robot serial_port:=/dev/ttyUSB0
```

### 3. Visualize

```bash
# See all published topics
ros2 topic list

# View camera feed
ros2 run rqt_image_view rqt_image_view /detection/image_annotated

# Open RViz2 with all topics
rviz2

# Query semantic map
ros2 topic echo /semantic_map/objects
```

---

## Node Reference

| Node | Input Topics | Output Topics | Key Tech |
|------|-------------|--------------|----------|
| `camera_node` | — | `/camera/image_raw` | OpenCV VideoCapture |
| `vision_preprocessing_node` | `/camera/image_raw` | `/vision/preprocessed` `/vision/motion_mask` `/vision/optical_flow` `/vision/edge_map` | MOG2, Farneback, Canny |
| `object_detection_node` | `/vision/preprocessed` | `/detection/image_annotated` `/detection/detections` | YOLOv8 (Ultralytics) |
| `tracking_node` | `/detection/detections` | `/tracking/tracks` `/tracking/image_annotated` | SORT: Kalman + Hungarian |
| `semantic_mapping_node` | `/detection/detections` `/tf` `/map` | `/semantic_map/objects` `/semantic_map/markers` `/semantic_map/image` | TF2, MarkerArray |
| `navigation_node` | `/map` `/semantic_map/objects` | `/navigation/frontier_image` → Nav2 goals | Frontier-Based Exploration |
| `motor_control_node` | `/cmd_vel` | `/odom` `/motor/left_rpm` `/motor/right_rpm` | Differential drive kinematics |

---

## Custom Messages

Defined in `autonomous_robot_interfaces/`:

```
Detection.msg          — Single YOLO detection with depth + track ID
DetectionArray.msg     — Array of detections with header
SemanticObject.msg     — World-frame object with observation history
SemanticMap.msg        — Complete semantic map snapshot
RobotState.msg         — Robot operational status
```

Services:
```
QueryMap.srv           — Query objects by class/radius
SetNavigationGoal.srv  — Send a navigation goal with reason
```

Actions:
```
Explore.action         — Autonomous exploration with coverage feedback
NavigateTo.action      — Navigate to pose with ETA feedback
```

---

## Hardware

### Minimal (Laptop Prototype)
- Any laptop / Raspberry Pi 4
- USB webcam (720p)
- YOLOv8 nano on CPU

### Recommended Robot Platform
```
Compute:        Raspberry Pi 4 (4GB) or Jetson Nano
Camera:         RealSense D435 (RGB + depth) or stereo webcam
LIDAR:          RPLIDAR A1 (optional — greatly improves SLAM)
Motor Driver:   L298N or TB6612FNG
MCU:            ESP32 (encoder feedback + PWM)
Chassis:        Differential drive, ~22cm wheelbase
Battery:        3S LiPo 2200mAh
```

### Better Setup (Jetson Orin)
```
Compute:        Jetson Orin NX
Camera:         ZED2 stereo camera (built-in IMU)
LIDAR:          RPLIDAR S1
Motor Driver:   Sabertooth 2x12
SLAM:           RTAB-Map (visual + LIDAR fusion)
Detection:      YOLOv8m on CUDA
```

---

## SLAM Integration

### slam_toolbox (recommended)
```bash
sudo apt install ros-humble-slam-toolbox
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=false
```

### RTAB-Map (for depth cameras)
```bash
sudo apt install ros-humble-rtabmap-ros
ros2 launch rtabmap_launch rtabmap.launch.py \
  rgb_topic:=/camera/image_raw \
  depth_topic:=/camera/depth/image_raw \
  camera_info_topic:=/camera/camera_info
```

---

## Development Phases

| Phase | Goal | Estimated Time |
|-------|------|----------------|
| **1 — Camera + RViz2** | Publish webcam frames, visualize | 1 day |
| **2 — Classical CV** | Motion detection, contours, optical flow | 2-3 days |
| **3 — YOLO Detection** | Real-time object detection + annotated feed | 2-3 days |
| **4 — Tracking** | SORT: persistent track IDs across frames | 2-3 days |
| **5 — SLAM** | Map environment, localize robot | 3-5 days |
| **6 — Semantic Map** | Fuse detections into world-frame map | 3-4 days |
| **7 — Exploration** | Frontier-based autonomous navigation | 4-5 days |
| **8 — Hardware** | Port to real robot, motor control | 3-7 days |

---

## Stretch Goals

- **Multi-robot exploration** — Share maps via DDS / custom topics
- **Voice commands** — "Go to the chair" → semantic goal
- **Human following** — Track person ID, follow at safe distance
- **Anomaly detection** — Alert on unexpected objects
- **3D reconstruction** — ORB-SLAM3 + point cloud export

---

## Troubleshooting

### No camera feed
```bash
ls /dev/video*                    # check device exists
v4l2-ctl --list-devices           # list all cameras
ros2 param set /camera_node device_id 1   # try device 1
```

### YOLO too slow
```bash
# Use nano model
ros2 param set /object_detection_node model_path yolov8n.pt
# Or run at 320x240
ros2 param set /camera_node width 320
ros2 param set /camera_node height 240
```

### Transform errors
```bash
ros2 run tf2_tools view_frames.py   # check TF tree
ros2 topic echo /tf                 # watch transforms
```

---

## License
Apache 2.0 — see LICENSE
