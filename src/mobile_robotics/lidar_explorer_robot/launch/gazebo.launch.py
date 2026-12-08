import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_path = get_package_share_directory('lidar_explorer_robot')
    xacro_file = os.path.join(pkg_path, 'urdf', 'lidar_explorer_robot.urdf.xacro')
    world_file = os.path.join(pkg_path, 'worlds', 'obstacles.world')
    bridge_cfg = os.path.join(pkg_path, 'config', 'bridge_topics.yaml')
    rviz_file = os.path.join(pkg_path, 'rviz', 'lidar_explorer_robot.rviz')
    robot_description = xacro.process_file(xacro_file).toxml()

    gui_arg = DeclareLaunchArgument('gui', default_value='false')
    gui = LaunchConfiguration('gui')

    return LaunchDescription([
        gui_arg,
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', '-s', world_file],
            output='screen',
        ),
        ExecuteProcess(
            cmd=['gz', 'sim', '-g'],
            condition=IfCondition(gui),
            output='screen',
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=['-topic', '/robot_description', '-name', 'lidar_explorer_robot', '-z', '0.15'],
            output='screen',
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            parameters=[{'config_file': bridge_cfg}],
            output='screen',
        ),
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
                    parameters=[{'use_sim_time': True}],
                    output='screen',
                ),
            ],
        ),
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['diff_drive_controller', '--controller-manager', '/controller_manager'],
                    parameters=[{'use_sim_time': True}],
                    output='screen',
                ),
                Node(
                    package='lidar_explorer_robot',
                    executable='autonomous_navigator_node',
                    name='autonomous_navigator_node',
                    parameters=[{'use_sim_time': True}],
                    output='screen',
                ),
                Node(
                    package='lidar_explorer_robot',
                    executable='odometry_monitor_node',
                    name='odometry_monitor_node',
                    parameters=[{'use_sim_time': True}],
                    output='screen',
                ),
            ],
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
