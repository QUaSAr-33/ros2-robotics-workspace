from launch import LaunchDescription
from launch_ros.actions import Node
def generate_launch_description():
    return LaunchDescription([
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='camera',
            name='camera_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='process',
            name='preprocessing_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='detect',
            name='object_detection_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='track',
            name='tracking_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='map',
            name='semantic_mapping_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='navigate',
            name='navigation_node',
            prefix='tilix -e',
            shell=True
        ),
        Node(
            package='autonomous_indoor_exploration_and_mapping_robot',
            executable='control',
            name='motor_control_node',
            prefix='tilix -e',
            shell=True
        ),
        

    ])