import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_dir = get_package_share_directory('diff_robot')
    urdf_file_path = os.path.join(pkg_dir, 'urdf', 'diff_robot.urdf')
    rviz_config_file_path = os.path.join(pkg_dir, 'urdf', 'rviz.rviz')
    
    with open(urdf_file_path, 'r') as infp:
        robot_desc = infp.read()

    return LaunchDescription([
        # 1. Gazebo Harmonic (Headless Server '-s' and Unpaused '-r')
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
            ]),
            # Passed as a single static string to guarantee it parses correctly
            launch_arguments={'gz_args': '-r -s -v 4 empty.sdf'}.items()
        ),

        # 2. Clock Bridge
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
            output='screen'
        ),

        # 3. Spawn Robot Entity
        Node(
            package='ros_gz_sim', 
            executable='create',
            arguments=['-name', 'diff_robot', '-file', urdf_file_path, '-x', '-0.14', '-y', '-2.06', '-z', '0.15'],
            output='screen'
        ),

        # 4. Robot State Publisher
        Node(
            package='robot_state_publisher', 
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_desc, 'use_sim_time': True}],
            remappings=[("/diff_drive_controller/cmd_vel_unstamped", "/cmd_vel")]
        ),

        # 5. RViz2
        Node(
            package='rviz2', 
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config_file_path],
            additional_env={'QT_QPA_PLATFORM': 'xcb'}
        ),

        # 6. Delayed Spawner: Joint State Broadcaster (Wait 5 seconds for physics to start)
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['joint_state_broadcaster', '--ros-args', '-p', 'use_sim_time:=true'],
                    output='screen',
                ),
            ]
        ),

        # 7. Delayed Spawner: Diff Drive Controller (Wait 8 seconds to avoid service deadlocks)
        TimerAction(
            period=8.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['diff_drive_controller', '--ros-args', '-p', 'use_sim_time:=true'], 
                    output='screen',
                ),
            ]
        )
    ])