from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Convenience entry point forwarding arguments to semantic_exploration_robot.launch.py."""
    args = [
        DeclareLaunchArgument("mode", default_value="sim"),
        DeclareLaunchArgument("device_id", default_value="0"),
        DeclareLaunchArgument("video_file", default_value=""),
        DeclareLaunchArgument("synthetic", default_value="false"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("use_slam", default_value="false"),
    ]
    return LaunchDescription(args + [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([
                    FindPackageShare("semantic_exploration_robot"),
                    "launch",
                    "semantic_exploration_robot.launch.py",
                ])
            ),
            launch_arguments={
                "mode": LaunchConfiguration("mode"),
                "device_id": LaunchConfiguration("device_id"),
                "video_file": LaunchConfiguration("video_file"),
                "synthetic": LaunchConfiguration("synthetic"),
                "gui": LaunchConfiguration("gui"),
                "use_slam": LaunchConfiguration("use_slam"),
            }.items(),
        )
    ])
