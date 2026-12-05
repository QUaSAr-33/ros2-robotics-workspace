"""
launch/debug.launch.py

Launches only camera + road_profile + visualization for visual debugging.
Use this when you want to test CV without running the full control loop.

Usage:
  ros2 launch adaptive_suspension debug.launch.py
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('adaptive_suspension')
    params_file = os.path.join(pkg_dir, 'config', 'params.yaml')

    camera_index_arg = DeclareLaunchArgument(
        'camera_index', default_value='0',
        description='OpenCV camera device index')

    camera_node = Node(
        package='adaptive_suspension',
        executable='camera_node',
        name='camera_node',
        output='screen',
        emulate_tty=True,
        parameters=[params_file,
                    {'camera_index': LaunchConfiguration('camera_index')}],
    )

    road_profile_node = Node(
        package='adaptive_suspension',
        executable='road_profile_node',
        name='road_profile_node',
        output='screen',
        emulate_tty=True,
        parameters=[params_file],
    )

    visualization_node = Node(
        package='adaptive_suspension',
        executable='visualization_node',
        name='visualization_node',
        output='screen',
        emulate_tty=True,
        parameters=[params_file],
    )

    return LaunchDescription([
        camera_index_arg,
        camera_node,
        road_profile_node,
        visualization_node,
    ])
