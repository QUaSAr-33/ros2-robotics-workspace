# `camera_digital_twin`

Full-frame camera 3D digital twin and road surface understanding pipeline (`RViz2` + `Gazebo Harmonic` + adaptive suspension outputs).

## Architecture

Launches 13 nodes via `launch/system.launch.py`:

1. **Sensor Layer**:
   - `camera_node`: Publishes real video/webcam or perspective 3D synthetic road scenes (`bump`, `pothole`, `obstacle`) on `/camera/image_raw` and `/camera/camera_info`.
   - `preprocessing_node`: Undistorts/rectifies and equalizes frames onto `/camera/rectified` (BGR) and `/camera/preprocessed` (mono).
2. **Dense 3D Digital Twin & Gazebo Sync**:
   - `dense_digital_twin_node`: Computes per-frame dense `DISOpticalFlow` + exact pinhole ray projection over all `640×480` pixels (`pixel_stride=1`), fits a 5-term quadratic road-flow plane, and segments pixels into `GROUND`, `POTHOLE`, `BUMP`, `OBSTACLE`, and `SKY`. Publishes `/twin/pointcloud`, `/twin/semantic_pointcloud`, `/twin/surface_mesh` (`64×48` `TRIANGLE_LIST`), `/twin/object_markers`, `/twin/occupancy_grid`, `/twin/depth_map`, `/twin/elevation_map`, `/twin/segmentation`, `/twin/dense_flow_vis`, `/twin/scene_summary`, and `odom -> base_link -> camera_frame` TF.
   - `gazebo_twin_bridge_node`: Optionally synchronizes `terrain_tile_0..23`, pooled anomalies/obstacles, and `ego_vehicle` atomically in Gazebo Harmonic (`worlds/digital_twin_road.world`) via `/world/digital_twin_world/set_pose_vector`.
3. **Motion, Geometry & Suspension Estimation**:
   - `stabilization_node`, `sparse_optical_flow_node`, `ground_flow_modeling_node`, `residual_analysis_node`, `clustering_and_region_formation_node`, `temporal_tracker_node`
   - `surface_estimation_node` & `decision_node`: Fuses `/twin/scene_summary` to emit `/surface/estimation`, `/suspension/decision`, and `/suspension/damping_command`.
   - `visualization_node`: Composite `480×1000` dashboard published on `/camera_digital_twin/visualization`.

## Usage

```bash
# Headless digital twin + RViz pipeline (synthetic road feed fallback)
ros2 launch camera_digital_twin system.launch.py

# Live camera or video with RViz2 + Gazebo Harmonic 3D road twin
ros2 launch camera_digital_twin system.launch.py use_rviz:=true use_gz:=true gui:=true
```
