import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('chaos_agent')
    config_file = os.path.join(pkg_share, 'config', 'camera_params.yaml')
    urdf_file = os.path.join(pkg_share, 'urdf', 'chaos_turret.urdf')
    world_file = os.path.join(pkg_share, 'worlds', 'turret_range.sdf')
    rviz_file = os.path.join(pkg_share, 'rviz', 'chaos_turret.rviz')

    with open(urdf_file, 'r') as f:
        robot_description = f.read()

    args = [
        DeclareLaunchArgument('mode', default_value='sim', description="'sim' or 'hardware'"),
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('camera_url', default_value=''),
        DeclareLaunchArgument('video_path', default_value=''),
        DeclareLaunchArgument('synthetic', default_value='false'),
        DeclareLaunchArgument('device_id', default_value='0'),
        DeclareLaunchArgument('fps', default_value='30'),
        DeclareLaunchArgument('width', default_value='640'),
        DeclareLaunchArgument('height', default_value='480'),
        DeclareLaunchArgument('gui', default_value='false', description='Open RViz2 visualization'),
        DeclareLaunchArgument('use_gz', default_value='false', description='Launch Gazebo Harmonic 3D range'),
    ]

    mode = LaunchConfiguration('mode')
    synthetic = LaunchConfiguration('synthetic')
    gui = LaunchConfiguration('gui')
    use_gz = LaunchConfiguration('use_gz')

    simulation_mode = PythonExpression(["'", mode, "' != 'hardware'"])
    gz_enabled = PythonExpression(["'", use_gz, "' == 'true'"])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_file}'}.items(),
        condition=IfCondition(gz_enabled),
    )

    gz_spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'chaos_turret', '-topic', 'robot_description', '-z', '0.0'],
        output='screen',
        condition=IfCondition(gz_enabled),
    )

    gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/turret/pan_cmd@std_msgs/msg/Float64]gz.msgs.Double',
            '/turret/tilt_cmd@std_msgs/msg/Float64]gz.msgs.Double',
        ],
        output='screen',
        condition=IfCondition(gz_enabled),
    )

    return LaunchDescription(args + [
        SetEnvironmentVariable(name='QT_QPA_PLATFORM', value='xcb'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='chaos_agent',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[
                config_file,
                {
                    'camera_url': LaunchConfiguration('camera_url'),
                    'video_path': LaunchConfiguration('video_path'),
                    'synthetic': synthetic,
                    'device_id': LaunchConfiguration('device_id'),
                    'fps': LaunchConfiguration('fps'),
                    'width': LaunchConfiguration('width'),
                    'height': LaunchConfiguration('height'),
                },
            ],
        ),
        Node(
            package='chaos_agent',
            executable='perception_node',
            name='perception_node',
            output='screen',
            parameters=[{'enable_synthetic_person': synthetic}],
        ),
        Node(
            package='chaos_agent',
            executable='tracking_node',
            name='tracking_node',
            output='screen',
        ),
        Node(
            package='chaos_agent',
            executable='brain_node',
            name='brain_node',
            output='screen',
        ),
        Node(
            package='chaos_agent',
            executable='control_node',
            name='control_node',
            output='screen',
        ),
        Node(
            package='chaos_agent',
            executable='action_node',
            name='action_node',
            output='screen',
            parameters=[{
                'simulation_mode': simulation_mode,
                'serial_port': LaunchConfiguration('serial_port'),
                'use_gz_sim': gz_enabled,
            }],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_file],
            additional_env={'QT_QPA_PLATFORM': 'xcb'},
            condition=IfCondition(gui),
            output='screen',
        ),
        gz_sim,
        gz_spawn,
        gz_bridge,
    ])
