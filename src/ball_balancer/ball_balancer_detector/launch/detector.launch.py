import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('ball_balancer_detector')
    config_file = os.path.join(pkg_dir, 'config', 'detector.yaml')

    return LaunchDescription([
        Node(
            package='ball_balancer_detector',
            executable='detector',
            name='ball_balancer_detector',
            output='screen',
            parameters=[config_file],
        )
    ])
