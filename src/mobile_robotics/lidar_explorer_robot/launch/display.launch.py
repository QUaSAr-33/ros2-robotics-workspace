import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_path = get_package_share_directory('lidar_explorer_robot')
    xacro_file = os.path.join(pkg_path, 'urdf', 'lidar_explorer_robot.urdf.xacro')
    rviz_file = os.path.join(pkg_path, 'rviz', 'lidar_explorer_robot.rviz')
    robot_desc = xacro.process_file(xacro_file).toxml()

    gui_arg = DeclareLaunchArgument('gui', default_value='false')
    gui = LaunchConfiguration('gui')

    return LaunchDescription([
        gui_arg,
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_desc}],
            output='screen',
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            condition=UnlessCondition(gui),
            output='screen',
        ),
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            condition=IfCondition(gui),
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
