"""
launch/adaptive_suspension.launch.py

Launches all adaptive suspension nodes with shared params.

Usage:
  ros2 launch adaptive_suspension adaptive_suspension.launch.py
  ros2 launch adaptive_suspension adaptive_suspension.launch.py camera_index:=1
  ros2 launch adaptive_suspension adaptive_suspension.launch.py method:=manual manual_speed_mps:=8.0
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('adaptive_suspension')
    params_file = os.path.join(pkg_dir, 'config', 'params.yaml')

    # ── Launch arguments (overrides) ─────────────────────────────────────────
    camera_index_arg = DeclareLaunchArgument(
        'camera_index', default_value='0',
        description='OpenCV camera device index (0 = /dev/video0)')

    method_arg = DeclareLaunchArgument(
        'method', default_value='optical_flow',
        description='Speed estimation method: optical_flow | manual')

    manual_speed_arg = DeclareLaunchArgument(
        'manual_speed_mps', default_value='5.0',
        description='Speed (m/s) when method=manual')

    serial_port_arg = DeclareLaunchArgument(
        'serial_port', default_value='/dev/ttyUSB0',
        description='Serial port for damper hardware output')

    log_info = LogInfo(msg='Starting Adaptive Suspension System...')

    # ── Nodes ─────────────────────────────────────────────────────────────────

    camera_node = Node(
        package='adaptive_suspension',
        executable='camera_node',
        name='camera_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[
            params_file,
            {'camera_index': LaunchConfiguration('camera_index')},
        ],
    )

    road_profile_node = Node(
        package='adaptive_suspension',
        executable='road_profile_node',
        name='road_profile_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[params_file],
    )

    vehicle_speed_node = Node(
        package='adaptive_suspension',
        executable='vehicle_speed_node',
        name='vehicle_speed_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[
            params_file,
            {'method': LaunchConfiguration('method'),
             'manual_speed_mps': LaunchConfiguration('manual_speed_mps')},
        ],
    )

    predetection_node = Node(
        package='adaptive_suspension',
        executable='predetection_node',
        name='predetection_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[params_file],
    )

    pid_controller_node = Node(
        package='adaptive_suspension',
        executable='pid_controller_node',
        name='pid_controller_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[params_file],
    )

    serial_output_node = Node(
        package='adaptive_suspension',
        executable='serial_output_node',
        name='serial_output_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[
            params_file,
            {'port': LaunchConfiguration('serial_port')},
        ],
    )

    visualization_node = Node(
        package='adaptive_suspension',
        executable='visualization_node',
        name='visualization_node',
        output='screen',
        emulate_tty=True,
        prefix = 'tilix -e',
        shell=True,
        parameters=[params_file],
    )

    return LaunchDescription([
        camera_index_arg,
        method_arg,
        manual_speed_arg,
        serial_port_arg,
        log_info,
        camera_node,
        road_profile_node,
        vehicle_speed_node,
        predetection_node,
        pid_controller_node,
        serial_output_node,
        visualization_node,
    ])
