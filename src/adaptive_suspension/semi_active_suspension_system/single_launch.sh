#!/bin/zsh

source /opt/ros/jazzy/setup.zsh
source ~/ros2_ws/install/setup.zsh

ros2 launch semi_active_suspension_system system.launch.py \
video_path:=/home/admirer/Videos/Pothole_Suspension_Dataset/fpv_pothole2.mp4
