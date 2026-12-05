from launch import LaunchDescription
from launch_ros.actions import Node
def generate_launch_description():
    return LaunchDescription([
        Node(
            package='vision_turret',
            executable='camera',
            name='camera_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='vision_turret',
            executable='detect',
            name='detect',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='vision_turret',
            executable='x_control',
            name='x_control',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='vision_turret',
            executable='y_control',
            name='y_control',
            prefix='tilix -e',
            shell=True
        ),
        
        Node(
            package='vision_turret',
            executable='arduino',
            name='arduino',
            prefix='tilix -e',
            shell=True

        )
    ])