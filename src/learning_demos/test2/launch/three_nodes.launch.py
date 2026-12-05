from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='test2',
            executable='node1',
            name='node1',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='test2',
            executable='node2',
            name='node2',
            prefix='tilix -e',
            shell=True

        ),
        Node(
            package='test2',
            executable='node3',
            name='node3',
            prefix='tilix -e',
            shell=True
        )
    ])