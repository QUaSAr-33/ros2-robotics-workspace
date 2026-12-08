#!/bin/bash
# ============================================================
# setup.sh  —  Development environment setup
# Autonomous Indoor Exploration & Mapping Robot
# ============================================================
# Tested on: Pop!_OS / Ubuntu 24.04 + ROS2 Jazzy
# Run once: bash setup.sh
# ============================================================

set -e
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

log()  { echo -e "${GREEN}[SETUP]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
err()  { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# ── Check ROS2 ──────────────────────────────────────────────────────────────
log "Checking ROS2 installation..."
if ! command -v ros2 &>/dev/null; then
    err "ROS2 not found. Install ROS2 Jazzy from: https://docs.ros.org/en/jazzy/Installation.html"
fi

ROS_DISTRO=$(ros2 pkg list 2>/dev/null && echo "ok" || echo "no")
log "ROS2 found: $(ros2 --version 2>&1 | head -1)"

# ── System packages ─────────────────────────────────────────────────────────
log "Installing system packages for ROS2 Jazzy..."
sudo apt-get update -qq

# Removed 'ros-jazzy-rviz2' as it is usually included in desktop/nav2 installs, 
# but kept essential nodes. Added python3-setuptools which Jazzy colcon environment often expects.
sudo apt-get install -y \
    python3-pip \
    python3-setuptools \
    python3-colcon-common-extensions \
    ros-jazzy-cv-bridge \
    ros-jazzy-image-transport \
    ros-jazzy-nav2-bringup \
    ros-jazzy-nav2-msgs \
    ros-jazzy-slam-toolbox \
    ros-jazzy-tf2-ros \
    ros-jazzy-tf2-geometry-msgs \
    ros-jazzy-visualization-msgs \
    || warn "Some apt packages failed to install — check your ROS2 Jazzy package sources"

# ── Python packages ─────────────────────────────────────────────────────────
log "Installing Python packages..."
# Added --break-system-packages flag because Ubuntu 24.04/Pop!_OS bases 
# enforce PEP 668 managed environments by default.
pip3 install --break-system-packages \
    ultralytics \
    opencv-python \
    numpy \
    scipy \
    pyserial \
    PyYAML \
    Pillow \
    2>/dev/null || warn "Python package installation encountered an issue (verify with pip3 list)"

# ── Create workspace ─────────────────────────────────────────────────────────
WORKSPACE=~/workspace/ros2_dev_ws
log "Setting up workspace at $WORKSPACE..."
mkdir -p "$WORKSPACE/src"

#if [ ! -L "$WORKSPACE/src/autonomous_robot" ]; then
#    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
#    ln -sfn "$SCRIPT_DIR" "$WORKSPACE/src/autonomous_robot"
#    log "Symlinked project into workspace"
#fi

# ── Build ────────────────────────────────────────────────────────────────────
cd "$WORKSPACE"
log "Building workspace (colcon)..."

if [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
else
    err "Could not source /opt/ros/jazzy/setup.bash. Is ROS2 Jazzy fully installed?"
fi

# Removed the tail suppression so you can actually diagnose compilation/linking errors if they happen
colcon build --packages-select semantic_exploration_robot || warn "Build had warnings or errors — check output above"

# ── Download YOLO model ──────────────────────────────────────────────────────
log "Downloading YOLOv8n model..."
python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
print('Model downloaded and ready.')
" || warn "Could not download YOLO model — run manually: python3 -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\""

# ── Completion ───────────────────────────────────────────────────────────────
cat <<EOF

${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}
${GREEN}  Setup complete for ROS2 Jazzy!${NC}
${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}

To launch the full robot pipeline:
  source ~/ros2_ws/install/setup.bash
  ros2 launch semantic_exploration_robot semantic_exploration_robot.launch.py mode:=sim

To test with a video file:
  ros2 launch semantic_exploration_robot semantic_exploration_robot.launch.py \\
    mode:=sim video_file:=/path/to/video.mp4

Individual nodes:
  ros2 run semantic_exploration_robot camera_node
  ros2 run semantic_exploration_robot vision_preprocessing_node
  ros2 run semantic_exploration_robot object_detection_node
  ros2 run semantic_exploration_robot tracking_node
  ros2 run semantic_exploration_robot semantic_mapping_node
  ros2 run semantic_exploration_robot navigation_node
  ros2 run semantic_exploration_robot motor_control_node

Visualize topics:
  ros2 topic list
  ros2 run rqt_image_view rqt_image_view
  rviz2

EOF
