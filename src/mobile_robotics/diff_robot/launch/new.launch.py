import os
import tempfile
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument(
            "gui",
            default_value="false",
            description="Start RViz2 automatically with this launch file.",
        ),
        DeclareLaunchArgument(
            "use_mock_hardware",
            default_value="true",
            description="Start robot with mock_components/GenericSystem hardware interface.",
        ),
    ]

    gui = LaunchConfiguration("gui")
    pkg_dir = get_package_share_directory("diff_robot")
    urdf_file = os.path.join(pkg_dir, "urdf", "diff_robot.urdf")
    with open(urdf_file, "r") as infp:
        robot_desc = infp.read().replace(
            "gz_ros2_control/GazeboSimSystem",
            "mock_components/GenericSystem",
        )
    robot_description = {"robot_description": robot_desc}

    ctrl_src_yaml = os.path.join(pkg_dir, "control", "diff_drive_controller.yaml")
    with open(ctrl_src_yaml, "r") as yfp:
        mock_yaml = yfp.read().replace("use_sim_time: true", "use_sim_time: false")
    mock_ctrl_file = os.path.join(tempfile.gettempdir(), "diff_robot_mock_controllers.yaml")
    with open(mock_ctrl_file, "w") as yfp:
        yfp.write(mock_yaml)

    rviz_config_file = PathJoinSubstitution(
        [FindPackageShare("diff_robot"), "urdf", "rviz.rviz"]
    )

    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[robot_description, mock_ctrl_file],
        output="both",
    )
    robot_state_pub_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[robot_description],
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        arguments=["-d", rviz_config_file],
        additional_env={"QT_QPA_PLATFORM": "xcb"},
        condition=IfCondition(gui),
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager",
                   "--param-file", mock_ctrl_file],
    )

    robot_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "diff_drive_controller",
            "--controller-manager", "/controller_manager",
            "--param-file", mock_ctrl_file,
            "--controller-ros-args", "-r /diff_drive_controller/cmd_vel_unstamped:=/cmd_vel",
        ],
    )

    delay_rviz_after_joint_state_broadcaster_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[rviz_node],
        )
    )

    delay_robot_controller_spawner_after_joint_state_broadcaster_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[robot_controller_spawner],
        )
    )

    return LaunchDescription(declared_arguments + [
        control_node,
        robot_state_pub_node,
        joint_state_broadcaster_spawner,
        delay_rviz_after_joint_state_broadcaster_spawner,
        delay_robot_controller_spawner_after_joint_state_broadcaster_spawner,
    ])
