from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument('video_path', default_value=''),
        DeclareLaunchArgument('synthetic', default_value='false'),
        DeclareLaunchArgument('gui', default_value='false'),
    ]

    return LaunchDescription(args + [
        Node(
            package='visual_object_tracker',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[{
                'video_path': LaunchConfiguration('video_path'),
                'synthetic': LaunchConfiguration('synthetic'),
            }],
        ),
        Node(
            package='visual_object_tracker',
            executable='preprocess_node',
            name='preprocess_node',
            output='screen',
        ),
        Node(
            package='visual_object_tracker',
            executable='feature_detection_node',
            name='feature_detection_node',
            output='screen',
        ),
        Node(
            package='visual_object_tracker',
            executable='tracking_node',
            name='tracking_node',
            output='screen',
        ),
        Node(
            package='visual_object_tracker',
            executable='visualization_node',
            name='visualization_node',
            output='screen',
            parameters=[{'gui': LaunchConfiguration('gui')}],
        ),
    ])
