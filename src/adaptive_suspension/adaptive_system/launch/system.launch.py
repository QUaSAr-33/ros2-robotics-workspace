from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    noise = LaunchConfiguration('noise')
    window = LaunchConfiguration('window')
    kp = LaunchConfiguration('kp')
    return LaunchDescription([
        DeclareLaunchArgument('noise', default_value='0.5'),
        DeclareLaunchArgument('window', default_value='5'),
        DeclareLaunchArgument('kp', default_value='1.0'),
        Node(
            package='adaptive_system',
            executable='sensor',
            parameters=[{'noise_level': noise}],
            prefix='tilix -e',
            shell=True
            ),
        Node(
            package='adaptive_system',
            executable='filter',
            parameters=[{'window_size': window}],
            prefix='tilix -e',
            shell=True
            ),
        Node(
            package='adaptive_system',
            executable='controller',
            parameters=[{'kp': kp}],
            prefix='tilix -e',
            shell=True
        ),
    ])
