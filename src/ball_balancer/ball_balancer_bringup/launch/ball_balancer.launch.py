import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    desc_pkg = get_package_share_directory('ball_balancer_description')
    det_pkg = get_package_share_directory('ball_balancer_detector')
    bringup_pkg = get_package_share_directory('ball_balancer_bringup')

    xacro_file = os.path.join(desc_pkg, 'urdf', 'ball_balancer.urdf.xacro')
    rviz_file = os.path.join(desc_pkg, 'rviz', 'ball_balancer.rviz')
    det_cfg = os.path.join(det_pkg, 'config', 'detector.yaml')
    ctrl_cfg = os.path.join(bringup_pkg, 'config', 'controller.yaml')
    robot_desc = xacro.process_file(xacro_file).toxml()

    args = [
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('simulation_mode', default_value='true'),
        DeclareLaunchArgument('camera_index', default_value='0'),
        DeclareLaunchArgument('serial_enabled', default_value='false'),
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
    ]

    gui = LaunchConfiguration('gui')
    sim_mode = LaunchConfiguration('simulation_mode')
    camera_index = LaunchConfiguration('camera_index')
    serial_enabled = LaunchConfiguration('serial_enabled')
    serial_port = LaunchConfiguration('serial_port')

    return LaunchDescription(args + [
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_desc}],
            output='screen',
        ),
        Node(
            package='ball_balancer_hardware',
            executable='hardware_node',
            name='ball_balancer_hardware',
            parameters=[{
                'simulation_mode': sim_mode,
                'camera_index': camera_index,
                'serial_enabled': serial_enabled,
                'serial_port': serial_port,
            }],
            output='screen',
        ),
        Node(
            package='ball_balancer_detector',
            executable='detector',
            name='ball_balancer_detector',
            parameters=[det_cfg],
            output='screen',
        ),
        Node(
            package='ball_balancer_estimator',
            executable='estimator',
            name='ball_balancer_estimator',
            output='screen',
        ),
        Node(
            package='ball_balancer_controller',
            executable='controller',
            name='ball_balancer_controller',
            parameters=[ctrl_cfg],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_file],
            additional_env={'QT_QPA_PLATFORM': 'xcb'},
            condition=IfCondition(gui),
            output='screen',
        ),
    ])
