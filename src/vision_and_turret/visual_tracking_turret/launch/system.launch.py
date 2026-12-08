from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument('camera_url', default_value=''),
        DeclareLaunchArgument('video_path', default_value=''),
        DeclareLaunchArgument('synthetic', default_value='false'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('use_tilix', default_value='false'),
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
    ]

    use_tilix = LaunchConfiguration('use_tilix')

    specs = [
        ('camera', 'camera_node', [{
            'camera_url': LaunchConfiguration('camera_url'),
            'video_path': LaunchConfiguration('video_path'),
            'synthetic': LaunchConfiguration('synthetic'),
        }]),
        ('detect', 'detect', [{'visualize': LaunchConfiguration('gui')}]),
        ('x_control', 'x_control', []),
        ('y_control', 'y_control', []),
        ('arduino', 'arduino', [{'port': LaunchConfiguration('serial_port')}]),
    ]

    nodes = []
    for exe, name, params in specs:
        nodes.append(Node(
            package='visual_tracking_turret',
            executable=exe,
            name=name,
            output='screen',
            parameters=params,
            condition=UnlessCondition(use_tilix),
        ))
        nodes.append(Node(
            package='visual_tracking_turret',
            executable=exe,
            name=name,
            prefix='tilix -e',
            shell=True,
            parameters=params,
            condition=IfCondition(use_tilix),
        ))

    return LaunchDescription(args + nodes)
