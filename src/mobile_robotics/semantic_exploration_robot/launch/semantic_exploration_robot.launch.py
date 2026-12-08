"""
semantic_exploration_robot.launch.py
====================================
Master launch file — starts the complete merged perception, mapping, EKF, and control pipeline.

Modes:
  sim   : camera_node + vision/tracking/semantic/reactive exploration pipeline (no hardware)
  robot : full stack including motor serial + slam_toolbox + nav2_bringup
"""

from launch import LaunchDescription
from launch.substitutions import PythonExpression
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
    LogInfo,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare



def generate_launch_description():

    # ── Launch Arguments ─────────────────────────────────────────────────────
    mode_arg = DeclareLaunchArgument(
        "mode",
        default_value="sim",
        description="Launch mode: 'sim' (no hardware) or 'robot' (full hardware)",
    )
    device_id_arg = DeclareLaunchArgument(
        "device_id", default_value="0", description="Webcam device index"
    )
    video_file_arg = DeclareLaunchArgument(
        "video_file", default_value="", description="Path to video file (optional)"
    )
    synthetic_arg = DeclareLaunchArgument(
        "synthetic", default_value="false", description="Force synthetic camera stream"
    )
    model_path_arg = DeclareLaunchArgument(
        "model_path", default_value="/home/admirer/workspace/models/yolo/yolov8n.pt", description="YOLO model path"
    )
    gui_arg = DeclareLaunchArgument(
        "gui", default_value="false", description="Launch RViz2 window"
    )
    conf_arg = DeclareLaunchArgument(
        "confidence", default_value="0.45", description="Detection confidence threshold"
    )
    serial_port_arg = DeclareLaunchArgument(
        "serial_port", default_value="/dev/ttyUSB0", description="Motor controller port"
    )
    use_slam_arg = DeclareLaunchArgument(
        "use_slam", default_value="false", description="Launch slam_toolbox and Nav2 stack"
    )

    mode       = LaunchConfiguration("mode")
    device_id  = LaunchConfiguration("device_id")
    video_file = LaunchConfiguration("video_file")
    synthetic  = LaunchConfiguration("synthetic")
    model_path = LaunchConfiguration("model_path")
    gui        = LaunchConfiguration("gui")
    confidence = LaunchConfiguration("confidence")
    serial_port = LaunchConfiguration("serial_port")
    use_slam   = LaunchConfiguration("use_slam")

    # ── Node Definitions ─────────────────────────────────────────────────────

    # 1. Camera Node
    camera_node = Node(
        package="semantic_exploration_robot",
        executable="camera_node",
        name="camera_node",
        parameters=[{
            "device_id":  device_id,
            "video_file": video_file,
            "synthetic":  synthetic,
            "width":      640,
            "height":     480,
            "fps":        30,
            "frame_id":   "camera_link",
        }],
        remappings=[],
        output="screen",
    )

    # 2. Vision Preprocessing Node
    vision_pre_node = Node(
        package="semantic_exploration_robot",
        executable="vision_preprocessing_node",
        name="vision_preprocessing_node",
        parameters=[{
            "enable_motion_detect": True,
            "enable_optical_flow":  True,
            "enable_edge_detect":   True,
            "blur_kernel":          5,
            "canny_low":            50,
            "canny_high":           150,
        }],
        output="screen",
    )

    # 3. Object Detection Node (starts 2s after camera — model load time)
    detection_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package="semantic_exploration_robot",
                executable="object_detection_node",
                name="object_detection_node",
                parameters=[{
                    "model_path":     model_path,
                    "confidence_min": confidence,
                    "iou_threshold":  0.45,
                    "device":         "cpu",
                    "max_det":        50,
                }],
                output="screen",
            )
        ],
    )

    # 4. Tracking Node
    tracking_node = Node(
        package="semantic_exploration_robot",
        executable="tracking_node",
        name="tracking_node",
        parameters=[{
            "max_age":       30,
            "min_hits":      3,
            "iou_threshold": 0.3,
        }],
        output="screen",
    )

    # 5. Semantic Mapping Node
    semantic_map_node = Node(
        package="semantic_exploration_robot",
        executable="semantic_mapping_node",
        name="semantic_mapping_node",
        parameters=[{
            "merge_dist_m":     1.0,
            "min_observations": 3,
            "publish_rate_hz":  2.0,
            "save_path":        "/tmp/semantic_map.json",
        }],
        output="screen",
    )

    # 6. Navigation Node
    nav_node = Node(
        package="semantic_exploration_robot",
        executable="navigation_node",
        name="navigation_node",
        parameters=[{
            "min_frontier_size": 5,
            "frontier_dist_min": 0.5,
            "frontier_dist_max": 8.0,
            "coverage_goal_pct": 80.0,
        }],
        output="screen",
    )

    # 7. Motor Control Node (Runs when mode == sim)
    # FIXED: Uses Python evaluation string mapping to dynamically check the launch argument
    motor_node_sim = Node(
        package="semantic_exploration_robot",
        executable="motor_control_node",
        name="motor_control_node",
        parameters=[{"simulation_mode": True}],
        condition=IfCondition(PythonExpression(["'", mode, "' == 'sim'"])),
        output="screen",
    )

    # 8. Motor Control Node (Runs when mode == robot)
    motor_node_robot = Node(
        package="semantic_exploration_robot",
        executable="motor_control_node",
        name="motor_control_node",
        parameters=[{
            "simulation_mode": False,
            "port":            serial_port,
            "wheel_radius_m":  0.065,
            "wheelbase_m":     0.22,
            "max_rpm":         200.0,
        }],
        condition=IfCondition(PythonExpression(["'", mode, "' == 'robot'"])),
        output="screen",
    )

    sensor_fusion_node = Node(
        package="semantic_exploration_robot",
        executable="sensor_fusion_node",
        name="sensor_fusion_node",
        parameters=[{
            "use_imu": False,
            "use_visual_odom": False,
            "publish_rate_hz": 20.0,
        }],
        output="screen",
    )

    # ── SLAM (slam_toolbox) & Nav2 (active when mode:=robot or use_slam:=true) ─
    slam_cond = IfCondition(PythonExpression(["'", mode, "' == 'robot' or '", use_slam, "' == 'true'"]))
    slam_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("slam_toolbox"),
                "launch", "online_async_launch.py"
            ])
        ),
        launch_arguments={"use_sim_time": "false"}.items(),
        condition=slam_cond,
    )

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("nav2_bringup"),
                "launch", "navigation_launch.py"
            ])
        ),
        condition=slam_cond,
    )

    # ── RViz2 ────────────────────────────────────────────────────────────────
    rviz_config = PathJoinSubstitution([
        FindPackageShare("semantic_exploration_robot"),
        "config", "robot.rviz",
    ])
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        additional_env={"QT_QPA_PLATFORM": "xcb"},
        condition=IfCondition(gui),
        output="screen",
    )
    tf_odom_base = Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="tf_odom_base",
            # x y z yaw pitch roll parent child
            arguments=["0", "0", "0", "0", "0", "0", "odom", "base_link"],
            condition=IfCondition(PythonExpression(["'", mode, "' == 'sim'"])),
    )

    tf_map_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_map_odom",
        arguments=["0", "0", "0", "0", "0", "0", "map", "odom"],
        condition=IfCondition(PythonExpression(["'", mode, "' == 'sim'"])),
    )

    tf_base_camera = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="tf_base_camera",
        arguments=["0", "0", "0.2", "0", "0", "0", "base_link", "camera_link"],
    )

    return LaunchDescription([
        # Arguments
        SetEnvironmentVariable(name='QT_QPA_PLATFORM', value='xcb'),
        mode_arg,
        device_id_arg,
        video_file_arg,
        synthetic_arg,
        model_path_arg,
        gui_arg,
        conf_arg,
        serial_port_arg,
        use_slam_arg,

        # Info
        LogInfo(msg="[semantic_exploration_robot] Launching full pipeline..."),

        # Vision pipeline
        camera_node,
        vision_pre_node,
        detection_node,
        tracking_node,
        semantic_map_node,

        # Navigation, EKF & control
        nav_node,
        sensor_fusion_node,
        motor_node_sim,
        motor_node_robot,

        # Subsystems
        rviz_node,     
        slam_node,     
        nav2_launch,   
        # ── Static Transforms (Fills the gap for Nav2 in Simulation) ─────────────
        

        # Fake Transforms for Nav2
        tf_odom_base,
        tf_map_odom,
        tf_base_camera,
        
    
    ])