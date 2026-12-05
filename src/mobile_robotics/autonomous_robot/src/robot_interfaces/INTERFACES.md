# ============================================================
# autonomous_robot_interfaces — Custom Messages & Services
# ============================================================
# Place this folder as its own ROS2 package alongside the main
# package so all nodes can import shared types.
#
# File layout:
#   autonomous_robot_interfaces/
#     msg/
#       Detection.msg
#       DetectionArray.msg
#       SemanticObject.msg
#       SemanticMap.msg
#       RobotState.msg
#     srv/
#       ExploreArea.srv
#       QueryMap.srv
#       SetNavigationGoal.srv
#     action/
#       Explore.action
#       NavigateTo.action
# ============================================================

# ---------- msg/Detection.msg ----------
# Single object detection from YOLO or any detector
# Header   header          # timestamp + frame_id
# string   class_name      # e.g. "chair", "person", "door"
# int32    class_id        # numeric COCO/custom class ID
# float32  confidence      # 0.0–1.0
# float32  bbox_x          # top-left x in image pixels
# float32  bbox_y          # top-left y in image pixels
# float32  bbox_w          # width in pixels
# float32  bbox_h          # height in pixels
# float32  depth_m         # depth in metres (-1 if unknown)
# float32[3] position_3d   # x,y,z in camera frame (if depth available)
# int32    track_id        # -1 if not tracked yet

# ---------- msg/DetectionArray.msg ----------
# Header                  header
# autonomous_robot_interfaces/Detection[] detections

# ---------- msg/SemanticObject.msg ----------
# Header   header
# string   label           # class name
# int32    object_id       # unique map-level ID
# float32  map_x           # position in map frame (metres)
# float32  map_y
# float32  map_z
# float32  confidence_avg  # averaged across observations
# int32    observation_count
# float32[4] bbox_map      # bounding box in map frame (x,y,w,h)

# ---------- msg/SemanticMap.msg ----------
# Header                                header
# autonomous_robot_interfaces/SemanticObject[] objects
# string[] categories_present          # unique class names seen

# ---------- msg/RobotState.msg ----------
# string   state           # "exploring" | "navigating" | "mapping" | "idle" | "stuck"
# float32  battery_pct
# float32  map_coverage_pct
# int32    objects_detected
# float32  pose_x
# float32  pose_y
# float32  heading_deg
# bool     slam_active
# bool     nav_active

# ---------- srv/QueryMap.srv ----------
# Request:
#   string category         # class to query, or "" for all
#   float32 radius_m        # search radius around robot (-1 = entire map)
# Response:
#   autonomous_robot_interfaces/SemanticObject[] objects
#   bool success
#   string message

# ---------- srv/SetNavigationGoal.srv ----------
# Request:
#   float32 goal_x
#   float32 goal_y
#   float32 goal_yaw        # desired heading (radians)
#   string  reason          # e.g. "explore_frontier"
# Response:
#   bool    accepted
#   string  goal_id
#   string  message

# ---------- action/Explore.action ----------
# Goal:
#   float32 target_coverage_pct   # stop when map coverage reaches this
#   float32 time_limit_s          # 0 = no limit
# Feedback:
#   float32 current_coverage_pct
#   int32   frontiers_remaining
#   int32   objects_found
# Result:
#   bool    success
#   float32 final_coverage_pct
#   int32   total_objects_found
#   string  message

# ---------- action/NavigateTo.action ----------
# Goal:
#   float32 x
#   float32 y
#   float32 yaw
# Feedback:
#   float32 distance_remaining_m
#   float32 eta_s
# Result:
#   bool    success
#   string  message
