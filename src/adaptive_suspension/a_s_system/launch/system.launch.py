from launch import LaunchDescription
from launch_ros.actions import Node
def generate_launch_description():
    return LaunchDescription([
        Node(
            package='a_s_system',
            executable='camera_node',
            name='camera_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='a_s_system',
            executable='preprocessing_node',
            name='preprocessing_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='a_s_system',
            executable='stabilization_node',
            name='stabilization_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='a_s_system',
            executable='optical_flow',
            name='optical_flow_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='a_s_system',
            executable='ground_model',
            name='ground_model_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='a_s_system',
            executable='analysis',
            name='analysis_node',
            prefix='tilix -e',
            shell=True
        ),
    ])