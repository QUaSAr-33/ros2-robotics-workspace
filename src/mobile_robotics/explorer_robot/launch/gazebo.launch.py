from launch import LaunchDescription
from launch.actions import ExecuteProcess

from launch_ros.actions import Node

from ament_index_python.packages import get_package_share_directory

import os
import xacro


def generate_launch_description():

    pkg_path = get_package_share_directory(
        "explorer_robot"
    )

    xacro_file = os.path.join(
        pkg_path,
        "urdf",
        "explorer_robot.urdf.xacro"
    )

    world_file = os.path.join(
        pkg_path,
        "worlds",
        "empty.world"
    )

    robot_description = xacro.process_file(
        xacro_file
    ).toxml()

    return LaunchDescription([

        ExecuteProcess(
            cmd=[
                "gz",
                "sim",
                "-s",
                "-v",
                "4",
                world_file
            ],
            output="screen"
        ),

        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[
                {
                    "robot_description":
                    robot_description
                }
            ]
        ),

        Node(
            package="ros_gz_sim",
            executable="create",
            arguments=[
                "-topic",
                "/robot_description",
                "-name",
                "explorer_robot"
            ],
            output="screen"
        )
    ])