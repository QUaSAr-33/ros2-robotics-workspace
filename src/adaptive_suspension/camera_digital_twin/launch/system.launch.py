import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('camera_digital_twin')
    world_file = os.path.join(pkg_share, 'worlds', 'digital_twin_road.world')
    rviz_file = os.path.join(pkg_share, 'rviz', 'digital_twin.rviz')

    args = [
        DeclareLaunchArgument('video_path', default_value=''),
        DeclareLaunchArgument('synthetic', default_value='false'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('gazebo', default_value='true'),
        DeclareLaunchArgument('pixel_stride', default_value='1'),
        DeclareLaunchArgument('use_tilix', default_value='false'),
    ]

    video_path = LaunchConfiguration('video_path')
    synthetic = LaunchConfiguration('synthetic')
    gui = LaunchConfiguration('gui')
    gazebo = LaunchConfiguration('gazebo')
    pixel_stride = LaunchConfiguration('pixel_stride')
    use_tilix = LaunchConfiguration('use_tilix')

    specs = [
        ('camera_node', 'camera_node', [{'video_path': video_path, 'synthetic': synthetic}]),
        ('preprocessing_node', 'preprocessing_node', []),
        ('stabilization_node', 'stabilization_node', []),
        ('optical_flow', 'optical_flow_node', []),
        ('dense_digital_twin_node', 'dense_digital_twin_node', [{'pixel_stride': pixel_stride}]),
        ('ground_model', 'ground_model_node', []),
        ('analysis', 'analysis_node', []),
        ('clustering_node', 'clustering_node', []),
        ('temporal_tracker_node', 'temporal_tracker_node', []),
        ('surface_estimation_node', 'surface_estimation_node', []),
        ('decision_node', 'decision_node', []),
        ('visualization_node', 'visualization_node', [{'gui': gui}]),
    ]

    actions = list(args)
    for exe, name, params in specs:
        actions.append(Node(
            package='camera_digital_twin',
            executable=exe,
            name=name,
            output='screen',
            parameters=params,
            condition=UnlessCondition(use_tilix),
        ))
        actions.append(Node(
            package='camera_digital_twin',
            executable=exe,
            name=name,
            prefix='tilix -e',
            shell=True,
            parameters=params,
            condition=IfCondition(use_tilix),
        ))

    # Gazebo Harmonic 3D Digital Twin server + SetEntityPose bridge + updater node
    actions.append(ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-s', world_file],
        condition=IfCondition(gazebo),
        output='screen',
    ))
    actions.append(ExecuteProcess(
        cmd=['gz', 'sim', '-g'],
        additional_env={'QT_QPA_PLATFORM': 'xcb'},
        condition=IfCondition(PythonExpression(["'", gazebo, "' == 'true' and '", gui, "' == 'true'"])),
        output='screen',
    ))
    actions.append(Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='digital_twin_gz_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/world/digital_twin_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',
        ],
        condition=IfCondition(gazebo),
        output='screen',
    ))
    actions.append(Node(
        package='camera_digital_twin',
        executable='gazebo_twin_bridge_node',
        name='gazebo_twin_bridge_node',
        condition=IfCondition(gazebo),
        output='screen',
    ))

    # RViz2 Digital Twin visualizer
    actions.append(Node(
        package='rviz2',
        executable='rviz2',
        name='digital_twin_rviz',
        arguments=['-d', rviz_file],
        additional_env={'QT_QPA_PLATFORM': 'xcb'},
        condition=IfCondition(gui),
        output='screen',
    ))

    return LaunchDescription(actions)
