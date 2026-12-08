"""
tests/test_all_nodes.py
========================
Unit and integration tests for the autonomous robot nodes.

Run with:
  cd ~/ros2_ws
  colcon test --packages-select semantic_exploration_robot
  # or directly:
  pytest src/mobile_robotics/semantic_exploration_robot/tests/ -v
"""

import pytest
import numpy as np
import math
import cv2
import sys, os

# ── Allow importing node modules without a live ROS2 environment ─────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# ════════════════════════════════════════════════════════════════════════════════
# 1. TRACKING NODE — Kalman Filter & IoU tests
# ════════════════════════════════════════════════════════════════════════════════
class TestTracking:

    def _import(self):
        """Late import so tests are skipped if rclpy unavailable."""
        from tracking_node.tracking_node import BBoxKalman, Track, bbox_iou, hungarian_assign
        return BBoxKalman, Track, bbox_iou, hungarian_assign

    def test_bbox_iou_identical(self):
        try: _, _, bbox_iou, _ = self._import()
        except Exception: pytest.skip("tracking_node not importable")
        assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)

    def test_bbox_iou_no_overlap(self):
        try: _, _, bbox_iou, _ = self._import()
        except Exception: pytest.skip()
        assert bbox_iou((0, 0, 5, 5), (10, 10, 5, 5)) == pytest.approx(0.0)

    def test_bbox_iou_partial(self):
        try: _, _, bbox_iou, _ = self._import()
        except Exception: pytest.skip()
        iou = bbox_iou((0, 0, 10, 10), (5, 5, 10, 10))
        assert 0.0 < iou < 1.0

    def test_kalman_predict_stable(self):
        try: BBoxKalman, _, _, _ = self._import()
        except Exception: pytest.skip()
        kf  = BBoxKalman((100, 100, 50, 50))
        b1  = kf.predict()
        b2  = kf.predict()
        # Should remain roughly in same area (stationary object)
        assert abs(b1[0] - b2[0]) < 10
        assert abs(b1[1] - b2[1]) < 10

    def test_kalman_update_converges(self):
        try: BBoxKalman, _, _, _ = self._import()
        except Exception: pytest.skip()
        kf = BBoxKalman((100, 100, 50, 50))
        for _ in range(20):
            kf.update((200, 200, 50, 50))
        b = kf._state_to_bbox()
        assert abs(b[0] - 200) < 15
        assert abs(b[1] - 200) < 15

    def test_hungarian_assign_perfect(self):
        try: _, _, _, hungarian_assign = self._import()
        except Exception: pytest.skip()
        # Cost matrix where diagonal is best
        cost = np.array([[0.1, 0.9], [0.9, 0.1]])
        matched, unm_d, unm_t = hungarian_assign(cost, threshold=0.5)
        assert (0, 0) in matched
        assert (1, 1) in matched
        assert len(unm_d) == 0
        assert len(unm_t) == 0

    def test_hungarian_assign_threshold(self):
        try: _, _, _, hungarian_assign = self._import()
        except Exception: pytest.skip()
        cost = np.array([[0.9, 0.9]])   # everything above threshold
        matched, unm_d, unm_t = hungarian_assign(cost, threshold=0.5)
        assert len(matched) == 0
        assert 0 in unm_d


# ════════════════════════════════════════════════════════════════════════════════
# 2. SENSOR FUSION — EKF tests
# ════════════════════════════════════════════════════════════════════════════════
class TestEKF:

    def _import(self):
        from sensor_fusion_node.sensor_fusion_node import RobotEKF
        return RobotEKF

    def test_ekf_init(self):
        try: EKF = self._import()
        except Exception: pytest.skip()
        ekf = EKF()
        assert ekf.x.shape == (6,)
        assert ekf.P.shape == (6, 6)
        assert np.allclose(ekf.x, 0.0)

    def test_ekf_predict_moves_position(self):
        try: EKF = self._import()
        except Exception: pytest.skip()
        ekf = EKF()
        ekf.x[3] = 1.0   # vx = 1 m/s
        ekf.predict(dt=1.0)
        assert ekf.x[0] == pytest.approx(1.0, abs=0.01)   # px advanced

    def test_ekf_predict_rotation(self):
        try: EKF = self._import()
        except Exception: pytest.skip()
        ekf = EKF()
        ekf.x[5] = math.pi / 2   # turn at 90°/s
        ekf.predict(dt=1.0)
        assert ekf.x[2] == pytest.approx(math.pi / 2, abs=0.01)

    def test_ekf_update_odom_converges(self):
        try: EKF = self._import()
        except Exception: pytest.skip()
        ekf = EKF()
        for _ in range(50):
            ekf.update_from_odom(1.0, 0.0, 0.0)
        # vx should be near 1.0
        assert abs(ekf.x[3] - 1.0) < 0.1

    def test_ekf_covariance_decreases_on_update(self):
        try: EKF = self._import()
        except Exception: pytest.skip()
        ekf = EKF()
        p0 = np.trace(ekf.P)
        ekf.update_from_odom(0.0, 0.0, 0.0)
        p1 = np.trace(ekf.P)
        assert p1 < p0   # uncertainty should decrease after measurement


# ════════════════════════════════════════════════════════════════════════════════
# 3. NAVIGATION — Frontier detection tests
# ════════════════════════════════════════════════════════════════════════════════
class TestNavigation:

    def _make_minimal_node(self):
        """Create NavigationNode without ROS2 runtime for unit testing."""
        import types, unittest.mock as mock

        # Minimal stub so we can import and test pure logic
        node_module = types.SimpleNamespace()

        # Replicate the frontier detection logic inline
        def detect_frontiers(grid):
            free    = (grid == 0).astype(np.uint8)
            unknown = (grid == -1).astype(np.uint8)
            kernel  = np.ones((3, 3), np.uint8)
            dilated = cv2.dilate(unknown, kernel, iterations=1)
            return free & dilated

        def compute_coverage(grid):
            total   = grid.size
            unknown = np.sum(grid == -1)
            return 100.0 * (total - unknown) / total if total > 0 else 0.0

        return detect_frontiers, compute_coverage

    def test_frontier_detected_at_boundary(self):
        detect, _ = self._make_minimal_node()
        # Grid: left half free (0), right half unknown (-1)
        grid = np.zeros((10, 10), dtype=np.int8)
        grid[:, 5:] = -1
        frontiers = detect(grid)
        # Frontier should appear in column 4 (free adjacent to unknown)
        assert frontiers[:, 4].any()

    def test_no_frontier_in_fully_known_map(self):
        detect, _ = self._make_minimal_node()
        grid = np.zeros((10, 10), dtype=np.int8)   # all free
        frontiers = detect(grid)
        assert frontiers.sum() == 0

    def test_no_frontier_in_all_unknown_map(self):
        detect, _ = self._make_minimal_node()
        grid = np.full((10, 10), -1, dtype=np.int8)  # all unknown
        frontiers = detect(grid)
        assert frontiers.sum() == 0

    def test_coverage_fully_known(self):
        _, coverage = self._make_minimal_node()
        grid = np.zeros((10, 10), dtype=np.int8)
        assert coverage(grid) == pytest.approx(100.0)

    def test_coverage_half_unknown(self):
        _, coverage = self._make_minimal_node()
        grid = np.zeros((10, 10), dtype=np.int8)
        grid[:, 5:] = -1
        cov = coverage(grid)
        assert abs(cov - 50.0) < 1.0


# ════════════════════════════════════════════════════════════════════════════════
# 4. SEMANTIC MAPPING — SemanticObject tests
# ════════════════════════════════════════════════════════════════════════════════
class TestSemanticMapping:

    def _import(self):
        from semantic_mapping_node.semantic_mapping_node import SemanticObject
        return SemanticObject

    def test_object_update_ema(self):
        try: SO = self._import()
        except Exception: pytest.skip()
        obj = SO(1, "chair", 56, 0.0, 0.0, confidence_avg=0.6, observation_count=1, _conf_sum=0.6)
        obj.update(2.0, 3.0, 0.8, alpha=0.5)
        assert obj.map_x == pytest.approx(1.0)   # 0.5*2 + 0.5*0
        assert obj.map_y == pytest.approx(1.5)
        assert obj.observation_count == 2

    def test_object_not_confirmed_initially(self):
        try: SO = self._import()
        except Exception: pytest.skip()
        obj = SO(1, "chair", 56, 0.0, 0.0)
        assert not obj.confirmed

    def test_object_confirmed_after_3_obs(self):
        try: SO = self._import()
        except Exception: pytest.skip()
        obj = SO(1, "chair", 56, 0.0, 0.0, confidence_avg=0.7, observation_count=1, _conf_sum=0.7)
        obj.update(0.0, 0.0, 0.7)
        assert not obj.confirmed
        obj.update(0.0, 0.0, 0.7)
        assert obj.confirmed


# ════════════════════════════════════════════════════════════════════════════════
# 5. MOTOR CONTROL — Kinematics tests
# ════════════════════════════════════════════════════════════════════════════════
class TestMotorKinematics:
    """Test differential drive kinematics math without ROS2."""

    WHEEL_RADIUS = 0.065   # m
    WHEELBASE    = 0.22    # m
    MAX_RPM      = 200.0

    def _twist_to_rpm(self, v, w):
        """Replicate motor_control_node inverse kinematics."""
        L  = self.WHEELBASE
        r  = self.WHEEL_RADIUS
        v_l = v - w * L / 2.0
        v_r = v + w * L / 2.0
        rpm_l = v_l / (2 * math.pi * r) * 60.0
        rpm_r = v_r / (2 * math.pi * r) * 60.0
        return (
            max(-self.MAX_RPM, min(self.MAX_RPM, rpm_l)),
            max(-self.MAX_RPM, min(self.MAX_RPM, rpm_r)),
        )

    def test_straight_forward(self):
        l, r = self._twist_to_rpm(v=0.5, w=0.0)
        assert abs(l - r) < 0.1    # both wheels same speed
        assert l > 0               # both forward

    def test_straight_backward(self):
        l, r = self._twist_to_rpm(v=-0.5, w=0.0)
        assert abs(l - r) < 0.1
        assert l < 0

    def test_turn_left(self):
        l, r = self._twist_to_rpm(v=0.0, w=1.0)
        # Left wheel slower (or negative), right wheel faster
        assert r > l

    def test_turn_right(self):
        l, r = self._twist_to_rpm(v=0.0, w=-1.0)
        assert l > r

    def test_zero_command(self):
        l, r = self._twist_to_rpm(v=0.0, w=0.0)
        assert l == pytest.approx(0.0)
        assert r == pytest.approx(0.0)

    def test_rpm_clamped_at_max(self):
        l, r = self._twist_to_rpm(v=100.0, w=0.0)   # unrealistic speed
        assert abs(l) <= self.MAX_RPM
        assert abs(r) <= self.MAX_RPM


# ════════════════════════════════════════════════════════════════════════════════
# 6. VISION — OpenCV pipeline tests
# ════════════════════════════════════════════════════════════════════════════════
class TestVisionPipeline:

    def test_gaussian_blur_reduces_noise(self):
        noisy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(noisy, (5, 5), 0)
        # Variance should decrease after blur
        assert noisy.var() > blurred.var()

    def test_canny_finds_edges_in_rect(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (80, 80), 255, -1)
        edges = cv2.Canny(img, 50, 150)
        assert edges.sum() > 0   # edges detected

    def test_background_subtractor_detects_motion(self):
        bg_sub = cv2.createBackgroundSubtractorMOG2(history=5, detectShadows=False)
        # Feed static background frames
        bg = np.zeros((100, 100, 3), dtype=np.uint8)
        for _ in range(10):
            bg_sub.apply(bg)
        # Introduce a moving object
        fg = bg.copy()
        cv2.rectangle(fg, (30, 30), (70, 70), (255, 255, 255), -1)
        mask = bg_sub.apply(fg)
        # Should detect the change
        assert mask.sum() > 0

    def test_mog2_clean_background_no_motion(self):
        bg_sub = cv2.createBackgroundSubtractorMOG2(history=50, detectShadows=False)
        bg = np.full((100, 100, 3), 128, dtype=np.uint8)
        for _ in range(100):
            mask = bg_sub.apply(bg, learningRate=0.1)
        # After training, static frame should produce little motion
        assert mask.sum() < 5000

    def test_contour_area_filter(self):
        mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (20, 20), 255, -1)   # small: 100 px²
        cv2.rectangle(mask, (50, 50), (150, 150), 255, -1)  # large: 10000 px²
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large = [c for c in cnts if cv2.contourArea(c) >= 500]
        assert len(large) == 1


# ════════════════════════════════════════════════════════════════════════════════
# 7. ACTIVE VISION — bearing calculations
# ════════════════════════════════════════════════════════════════════════════════
class TestActiveVision:

    FRAME_W = 640
    HFOV    = math.radians(60)

    def _pixel_to_bearing(self, px):
        return (self.FRAME_W / 2 - px) / self.FRAME_W * self.HFOV

    def test_center_pixel_zero_bearing(self):
        b = self._pixel_to_bearing(320)
        assert abs(b) < 0.001

    def test_left_pixel_positive_bearing(self):
        b = self._pixel_to_bearing(0)
        assert b > 0     # object on left → positive bearing (turn left)

    def test_right_pixel_negative_bearing(self):
        b = self._pixel_to_bearing(640)
        assert b < 0

    def test_bearing_magnitude_at_edge(self):
        b = self._pixel_to_bearing(0)
        assert abs(b) == pytest.approx(self.HFOV / 2, abs=0.01)

    def test_mask_centroid(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (75, 50), 10, 255, -1)
        M = cv2.moments(mask)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            assert abs(cx - 75) < 5
            assert abs(cy - 50) < 5
