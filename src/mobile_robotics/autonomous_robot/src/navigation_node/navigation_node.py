#!/usr/bin/env python3
"""
navigation_node.py
==================
Autonomous exploration using Frontier-Based Exploration (FBE).

A "frontier" is the boundary between known free space and unknown space
on the occupancy grid. The robot drives toward frontiers to maximise
new area discovered.

Algorithm:
  1. Receive occupancy grid from SLAM (/map)
  2. Detect frontiers (boundary cells: free ↔ unknown)
  3. Cluster frontiers into candidate goals
  4. Score candidates (size, distance, information gain)
  5. Send best candidate to Nav2 (action client)
  6. On arrival, repeat

Subscribes:
  /map             (nav_msgs/OccupancyGrid)
  /semantic_map/objects  (SemanticMap)

Publishes:
  /navigation/frontier_image  (Image)    — debug visualisation
  /navigation/status          (RobotState)

Parameters:
  min_frontier_size   : int   = 5       # cells
  frontier_dist_min   : float = 0.5     # m — don't target very close frontiers
  frontier_dist_max   : float = 8.0     # m
  goal_tolerance_m    : float = 0.4     # distance to consider goal reached
  stuck_timeout_s     : float = 30.0    # seconds without progress → stuck
  coverage_goal_pct   : float = 80.0    # stop exploring at this % coverage
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import math
from enum import Enum, auto
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from nav_msgs.msg import OccupancyGrid


class ExploreState(Enum):
    IDLE       = auto()
    EXPLORING  = auto()
    NAVIGATING = auto()
    STUCK      = auto()
    DONE       = auto()


class NavigationNode(Node):

    def __init__(self):
        super().__init__("navigation_node")

        # ── Parameters ──────────────────────────────────────────────────
        self.declare_parameter("min_frontier_size",  5)
        self.declare_parameter("frontier_dist_min",  0.5)
        self.declare_parameter("frontier_dist_max",  8.0)
        self.declare_parameter("goal_tolerance_m",   0.4)
        self.declare_parameter("stuck_timeout_s",    30.0)
        self.declare_parameter("coverage_goal_pct",  80.0)

        p = lambda n: self.get_parameter(n).value
        self.min_frontier  = p("min_frontier_size")
        self.dist_min      = p("frontier_dist_min")
        self.dist_max      = p("frontier_dist_max")
        self.cov_goal      = p("coverage_goal_pct")
        self.stuck_timeout = p("stuck_timeout_s")

        # ── State ────────────────────────────────────────────────────────
        self.state          = ExploreState.IDLE
        self.current_map:   OccupancyGrid | None = None
        self.robot_pose     = (0.0, 0.0, 0.0)
        self.active_goal    = None
        self.last_progress  = self.get_clock().now()
        self.prev_free_cells = 0

        # ── ROS ──────────────────────────────────────────────────────────
        self.bridge = CvBridge()

        self.sub_map = self.create_subscription(
            OccupancyGrid, "/map", self.map_callback, 10
        )

        self.pub_frontier = self.create_publisher(Image, "/navigation/frontier_image", 10)

        # Nav2 action client (simplified — in a real system use action client)
        # from nav2_msgs.action import NavigateToPose
        # self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        # ── Exploration timer (runs every 2s) ────────────────────────────
        self.timer = self.create_timer(2.0, self.explore_step)

        self.get_logger().info("Navigation node ready — Frontier-Based Exploration.")

    # ──────────────────────────────────────────────────────────────────
    def map_callback(self, msg: OccupancyGrid):
        self.current_map = msg

    # ──────────────────────────────────────────────────────────────────
    def explore_step(self):
        if self.current_map is None:
            return

        grid = self._parse_map(self.current_map)
        frontiers = self._detect_frontiers(grid)
        clusters  = self._cluster_frontiers(frontiers, self.current_map)
        best      = self._score_frontiers(clusters, grid)

        # Publish debug image
        self._publish_frontier_image(grid, frontiers, clusters, best)

        if best is None:
            self.get_logger().info("No frontiers found — exploration complete.")
            self.state = ExploreState.DONE
            return

        coverage = self._compute_coverage(grid)
        if coverage >= self.cov_goal:
            self.get_logger().info(f"Coverage goal {self.cov_goal}% reached.")
            self.state = ExploreState.DONE
            return

        # In a full system, send goal to Nav2 here:
        wx, wy = self._grid_to_world(best, self.current_map)
        self.get_logger().info(
            f"Explore → frontier at world ({wx:.2f}, {wy:.2f}) | "
            f"coverage={coverage:.1f}%"
        )

    # ──────────────────────────────────────────────────────────────────
    def _parse_map(self, msg: OccupancyGrid) -> np.ndarray:
        """Parse OccupancyGrid into a 2D numpy array: -1=unknown, 0=free, 100=occ."""
        return np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)

    # ──────────────────────────────────────────────────────────────────
    def _detect_frontiers(self, grid: np.ndarray) -> np.ndarray:
        """
        Find frontier cells: free cells (0) adjacent to unknown cells (-1).
        Returns binary mask (1=frontier, 0=not).
        """
        free    = (grid == 0).astype(np.uint8)
        unknown = (grid == -1).astype(np.uint8)

        kernel  = np.ones((3, 3), np.uint8)
        # Free cells that have at least one unknown neighbour
        dilated_unknown = cv2.dilate(unknown, kernel, iterations=1)
        frontiers = free & dilated_unknown
        return frontiers

    # ──────────────────────────────────────────────────────────────────
    def _cluster_frontiers(self, frontier_mask: np.ndarray,
                           map_msg: OccupancyGrid) -> list:
        """
        Cluster frontier pixels using connected components.
        Returns list of (centroid_row, centroid_col, size).
        """
        n_labels, labels = cv2.connectedComponents(frontier_mask.astype(np.uint8))
        clusters = []
        for lbl in range(1, n_labels):
            points = np.argwhere(labels == lbl)
            if len(points) < self.min_frontier:
                continue
            cr, cc = points.mean(axis=0)
            clusters.append((int(cr), int(cc), len(points)))
        return clusters

    # ──────────────────────────────────────────────────────────────────
    def _score_frontiers(self, clusters: list, grid: np.ndarray) -> tuple | None:
        """
        Score each frontier cluster.
        Higher score = better goal.
        Score = size_normalised - distance_normalised

        Returns (row, col) of best cluster centroid.
        """
        if not clusters:
            return None

        rx, ry, _ = self.robot_pose
        best_score = -1e9
        best_cell  = None

        for cr, cc, size in clusters:
            wx, wy = cr, cc  # simplified: treat grid cells as world for scoring
            dist = math.hypot(wx - rx, wy - ry)

            if dist < self.dist_min or dist > self.dist_max * 20:  # scale to cells
                continue

            # Combine size and proximity
            score = (size / 100.0) - (dist / 1000.0)
            if score > best_score:
                best_score = score
                best_cell  = (cr, cc)

        return best_cell

    # ──────────────────────────────────────────────────────────────────
    def _grid_to_world(self, cell: tuple, map_msg: OccupancyGrid) -> tuple:
        """Convert grid (row, col) → world (x, y)."""
        row, col = cell
        res = map_msg.info.resolution
        ox  = map_msg.info.origin.position.x
        oy  = map_msg.info.origin.position.y
        wx  = col * res + ox
        wy  = row * res + oy
        return (wx, wy)

    # ──────────────────────────────────────────────────────────────────
    def _compute_coverage(self, grid: np.ndarray) -> float:
        """Return percentage of map that is known (free or occupied)."""
        total   = grid.size
        unknown = np.sum(grid == -1)
        return 100.0 * (total - unknown) / total if total > 0 else 0.0

    # ──────────────────────────────────────────────────────────────────
    def _publish_frontier_image(self, grid, frontiers, clusters, best):
        """Render a colour image of the occupancy grid + frontiers."""
        h, w = grid.shape
        img  = np.zeros((h, w, 3), dtype=np.uint8)

        # Free = dark gray, Occupied = white, Unknown = black
        img[grid == 0]    = (80, 80, 80)
        img[grid == 100]  = (200, 200, 200)

        # Frontiers = cyan
        img[frontiers == 1] = (255, 220, 0)

        # Cluster centroids = blue circles
        for cr, cc, size in clusters:
            r = max(3, min(size // 10, 12))
            cv2.circle(img, (cc, cr), r, (255, 80, 0), -1)

        # Best frontier = red circle
        if best:
            cv2.circle(img, (best[1], best[0]), 8, (0, 0, 255), -1)
            cv2.circle(img, (best[1], best[0]), 12, (0, 0, 255), 2)

        # Scale up for visibility
        scale = max(1, 512 // max(h, w))
        if scale > 1:
            img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

        msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        self.pub_frontier.publish(msg)


# ──────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = NavigationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
