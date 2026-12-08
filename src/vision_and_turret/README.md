# Vision & Turret Pipelines (`vision_and_turret`)

Three modular computer-vision and visual-servo tracking packages in ROS 2 Jazzy (each supporting V4L2 webcam, video file, HTTP stream, or synthetic test feeds via `synthetic:=true`):

## 1. `visual_object_tracker` *(formerly `advanced_vision_pipeline`)*
5-node classical vision and tracking pipeline (`launch/system.launch.py`):
- Nodes: `camera_node`, `preprocess_node`, `feature_detection_node`, `tracking_node`, `visualization_node`
- Capabilities: Grayscale/CLAHE normalization, Canny edges (`/camera/edges`), motion masks, color/ORB feature detection (`/vision/detections_json`), Hungarian multi-object association (`/vision/tracks_json`), and composite OpenCV HUD (`/vision/pipeline_output`).
```bash
ros2 launch visual_object_tracker system.launch.py synthetic:=true gui:=true
```

## 2. `visual_tracking_turret` *(formerly `vision_turret`)*
5-node HSV target-tracking 2-axis pan/tilt stepper turret (`launch/system.launch.py`):
- Nodes: `camera`, `detect`, `x_control`, `y_control`, `arduino`
- Capabilities: Resized `320×240` HSV contour centroid detector (`/hand/position`, `/hand/detected`), PID pan/tilt stepper controllers (`/cmd_pan`, `/cmd_tilt`), and Arduino `P:<pan>,T:<tilt>` serial driver (`serial_port:=/dev/ttyUSB0`) with simulated turret angle state (`/turret/state`).
```bash
ros2 launch visual_tracking_turret system.launch.py synthetic:=true gui:=true
```

## 3. `visual_trajectory_predictor` *(formerly `motion_prediction`)*
6-node visual target detection, tracking, and Constant-Acceleration Kalman future path prediction (`launch/system.launch.py`):
- Nodes: `camera`, `detection`, `tracking`, `state_estimation`, `prediction`, `visualization`
- Capabilities: Red HSV detection (`/object/position`), jump-guarded tracking (`/object/tracked`), 6-state Constant-Acceleration Kalman filter (`[x, y, vx, vy, ax, ay]` on `/object/state` & `/object/state_json`), wall-bouncing trajectory rollout (`0.75 s` horizon on `/object/predicted_path`), and annotated visualization (`/visual_trajectory_predictor/visualization`).
```bash
ros2 launch visual_trajectory_predictor system.launch.py synthetic:=true gui:=true
```
