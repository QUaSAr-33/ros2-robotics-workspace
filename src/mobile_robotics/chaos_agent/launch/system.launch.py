from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    args = [
        DeclareLaunchArgument('camera_url',default_value=''),
        DeclareLaunchArgument('device_id',default_value='0'),
        DeclareLaunchArgument('fps',default_value='30'),
        DeclareLaunchArgument('width',default_value='640'),
        DeclareLaunchArgument('height',default_value='480'),





    ]
    camera_url = LaunchConfiguration('camera_url')
    device_id = LaunchConfiguration('device_id')
    fps = LaunchConfiguration('fps')
    width = LaunchConfiguration('width')
    height = LaunchConfiguration('height')

    config_file = os.path.join(
        get_package_share_directory('chaos_agent'),
        'config',
        'camera_params.yaml'
    )

    camera_node = Node(
        package='chaos_agent',
        executable='camera_node',
        name='camera_node',
        output='screen',
        parameters=[config_file]

    )
    return LaunchDescription(
        args + [
            camera_node
        ]
    )