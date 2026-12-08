# ============================================================
# Makefile — Autonomous Indoor Exploration & Mapping Robot
# ============================================================
# Usage:
#   make setup        # first-time install
#   make sim          # run simulation (no hardware)
#   make build        # build ROS2 workspace
#   make test         # run test suite
#   make clean        # remove build artifacts
#   make launch       # full ROS2 pipeline
#   make rviz         # open RViz2 with robot config
#   make record       # record all topics to bag
# ============================================================

WORKSPACE     := $(HOME)/ros2_ws
ROS_DISTRO    := jazzy
ROS_SETUP     := /opt/ros/$(ROS_DISTRO)/setup.bash
WS_SETUP      := $(WORKSPACE)/install/setup.bash
PKG           := semantic_exploration_robot
SERIAL_PORT   := /dev/ttyUSB0

# ── Colours ──────────────────────────────────────────────────
GREEN  := \033[0;32m
YELLOW := \033[1;33m
NC     := \033[0m

.PHONY: all setup build test sim launch robot slam nav2 rviz record clean help

all: help

# ── Help ──────────────────────────────────────────────────────
help:
	@echo ""
	@echo "$(GREEN)Autonomous Robot — Makefile targets$(NC)"
	@echo "─────────────────────────────────────"
	@echo "  make setup      First-time installation"
	@echo "  make build      Build ROS2 workspace"
	@echo "  make sim        Run simulation (webcam, no hardware)"
	@echo "  make launch     Full ROS2 pipeline"
	@echo "  make robot      Full pipeline with real hardware"
	@echo "  make slam       Launch SLAM (slam_toolbox)"
	@echo "  make nav2       Launch Nav2 stack"
	@echo "  make rviz       Open RViz2"
	@echo "  make test       Run pytest test suite"
	@echo "  make record     Record all topics to bag file"
	@echo "  make simulate   Run simulation_pipeline.py (no ROS2)"
	@echo "  make clean      Remove build artifacts"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────
setup:
	@echo "$(GREEN)[MAKE] Running setup...$(NC)"
	bash scripts/setup.sh

# ── Build ─────────────────────────────────────────────────────
build:
	@echo "$(GREEN)[MAKE] Building workspace...$(NC)"
	bash -c "source $(ROS_SETUP) && cd $(WORKSPACE) && colcon build --symlink-install --packages-select $(PKG)"

# ── Test ──────────────────────────────────────────────────────
test:
	@echo "$(GREEN)[MAKE] Running tests...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) 2>/dev/null || true && \
	  pytest tests/ -v --tb=short 2>&1"

# ── Simulation (no ROS2 needed) ───────────────────────────────
simulate:
	@echo "$(GREEN)[MAKE] Starting simulation pipeline...$(NC)"
	python3 scripts/simulate_pipeline.py

simulate-file:
	@echo "$(YELLOW)Usage: make simulate-file FILE=/path/to/video.mp4$(NC)"
	python3 scripts/simulate_pipeline.py --source $(FILE)

# ── ROS2 pipeline ─────────────────────────────────────────────
sim:
	@echo "$(GREEN)[MAKE] Launching ROS2 in simulation mode...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 launch $(PKG) semantic_exploration_robot.launch.py mode:=sim"

launch:
	@echo "$(GREEN)[MAKE] Launching full pipeline...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 launch $(PKG) semantic_exploration_robot.launch.py mode:=sim"

robot:
	@echo "$(GREEN)[MAKE] Launching with real hardware ($(SERIAL_PORT))...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 launch $(PKG) semantic_exploration_robot.launch.py \
	    mode:=robot serial_port:=$(SERIAL_PORT)"

# ── SLAM ──────────────────────────────────────────────────────
slam:
	@echo "$(GREEN)[MAKE] Launching slam_toolbox...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 launch slam_toolbox online_async_launch.py use_sim_time:=false"

# ── Nav2 ──────────────────────────────────────────────────────
nav2:
	@echo "$(GREEN)[MAKE] Launching Nav2...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 launch nav2_bringup navigation_launch.py \
	    params_file:=$(PWD)/config/nav2_params.yaml"

# ── RViz2 ─────────────────────────────────────────────────────
rviz:
	@echo "$(GREEN)[MAKE] Opening RViz2...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  rviz2 -d $(PWD)/config/robot.rviz"

# ── Record bag ────────────────────────────────────────────────
record:
	@echo "$(GREEN)[MAKE] Recording all topics...$(NC)"
	@mkdir -p ~/robot_bags
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 bag record -a -o ~/robot_bags/session_$$(date +%Y%m%d_%H%M%S)"

# ── Save map ──────────────────────────────────────────────────
save-map:
	@echo "$(GREEN)[MAKE] Saving SLAM map...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 run nav2_map_server map_saver_cli -f ~/robot_map"
	@echo "Saved to ~/robot_map.pgm and ~/robot_map.yaml"

# ── Teleop ────────────────────────────────────────────────────
teleop:
	@echo "$(GREEN)[MAKE] Starting keyboard teleoperation...$(NC)"
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && \
	  ros2 run teleop_twist_keyboard teleop_twist_keyboard \
	    --ros-args --remap cmd_vel:=/cmd_vel"

# ── Topic monitor ─────────────────────────────────────────────
monitor:
	bash -c "source $(ROS_SETUP) && source $(WS_SETUP) && ros2 topic list"

# ── Clean ─────────────────────────────────────────────────────
clean:
	@echo "$(YELLOW)[MAKE] Cleaning build artifacts...$(NC)"
	rm -rf $(WORKSPACE)/build/$(PKG)
	rm -rf $(WORKSPACE)/install/$(PKG)
	rm -rf $(WORKSPACE)/log
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "$(GREEN)Clean done.$(NC)"
