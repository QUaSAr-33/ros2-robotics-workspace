from launch import LaunchDescription
from launch_ros.actions import Node
def generate_launch_description():
    return LaunchDescription([
        Node(
            package='suspension_system',
            executable='camera',
            name='camera',
            prefix='tilix -e',
            shell=True,
            

        ),
        Node(
            package='suspension_system',
            executable='contour',
            name='contour',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='suspension_system',
            executable='distance',
            name='distance',
            prefix='tilix -e',
            shell=True

        )

    ])