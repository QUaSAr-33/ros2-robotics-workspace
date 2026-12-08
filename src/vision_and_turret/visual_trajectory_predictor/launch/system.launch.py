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
            package='visual_trajectory_predictor',
            executable='camera',
            name='camera_node',
            output='screen',
            parameters=[{
                'video_path': LaunchConfiguration('video_path'),
                'synthetic': LaunchConfiguration('synthetic'),
                'visualize': LaunchConfiguration('gui'),
            }],
        ),
        Node(
            package='visual_trajectory_predictor',
            executable='detection',
            name='detection_node',
            output='screen',
            parameters=[{'visualize': LaunchConfiguration('gui')}],
        ),
        Node(
            package='visual_trajectory_predictor',
            executable='tracking',
            name='tracking_node',
            output='screen',
        ),
        Node(
            package='visual_trajectory_predictor',
            executable='state_estimation',
            name='state_estimation_node',
            output='screen',
        ),
        Node(
            package='visual_trajectory_predictor',
            executable='prediction',
            name='prediction_node',
            output='screen',
        ),
        Node(
            package='visual_trajectory_predictor',
            executable='visualization',
            name='visualization_node',
            output='screen',
            parameters=[{'gui': LaunchConfiguration('gui')}],
        ),
    ])
