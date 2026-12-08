import os
import tempfile
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('diff_robot')
    urdf_file_path = os.path.join(pkg_dir, 'urdf', 'diff_robot.urdf')
    ctrl_yaml_path = os.path.join(pkg_dir, 'control', 'diff_drive_controller.yaml')
    rviz_config_file_path = os.path.join(pkg_dir, 'urdf', 'rviz.rviz')

    with open(urdf_file_path, 'r') as infp:
        robot_desc = infp.read().replace('__DIFF_DRIVE_CONTROLLER_YAML__', ctrl_yaml_path)

    # Write substituted URDF to temp file for `ros_gz_sim create -file`
    resolved_urdf = os.path.join(tempfile.gettempdir(), 'diff_robot_resolved.urdf')
    with open(resolved_urdf, 'w') as outfp:
        outfp.write(robot_desc)

    gui_arg = DeclareLaunchArgument('gui', default_value='false')
    gui = LaunchConfiguration('gui')

    return LaunchDescription([
        gui_arg,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
            ]),
            launch_arguments={'gz_args': '-r -s -v 4 empty.sdf'}.items(),
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
            output='screen',
        ),
        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=['-name', 'diff_robot', '-file', resolved_urdf, '-x', '0.0', '-y', '0.0', '-z', '0.15'],
            output='screen',
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_desc, 'use_sim_time': True}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config_file_path],
            additional_env={'QT_QPA_PLATFORM': 'xcb'},
            condition=IfCondition(gui),
        ),
        TimerAction(
            period=4.0,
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
            period=6.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['diff_drive_controller', '--controller-manager', '/controller_manager'],
                    parameters=[{'use_sim_time': True}],
                    output='screen',
                ),
                Node(
                    package='diff_robot',
                    executable='vel_publisher',
                    name='vel_publisher',
                    parameters=[{'use_sim_time': True}],
                    output='screen',
                ),
            ],
        ),
    ])
