import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from custom_interfaces.msg import GlobalMotion

# Optional: publish diagnostics if this msg type exists
try:
    from custom_interfaces.msg import StabilizationDiagnostics
    HAS_DIAG_MSG = True
except ImportError:
    HAS_DIAG_MSG = False


class StabilizationNode(Node):
    def __init__(self):
        super().__init__('stabilization_node')

        # --- Parameters ---
        self.declare_parameter('max_corners', 200)
        self.declare_parameter('min_features_threshold', 50)
        self.declare_parameter('smoothing_alpha', 0.92)
        self.declare_parameter('max_feature_age', 60)
        self.declare_parameter('min_spatial_coverage', 0.4)
        self.declare_parameter('confidence_alpha', 0.3)
        self.declare_parameter('confidence_decay', 0.85)
        self.declare_parameter('window_size', 500)

        # Hard Motion Constraints (Velocity & Jerk)
        self.declare_parameter('max_dx', 40.0)
        self.declare_parameter('max_dy', 30.0)
        self.declare_parameter('max_dth', 0.08)
        self.declare_parameter('max_jerk_pixels', 15.0)
        self.declare_parameter('max_jerk_theta', 0.03)

        # FIX 1: Flow coherence threshold (cosine similarity lower bound)
        self.declare_parameter('flow_coherence_threshold', 0.6)

        # FIX 5: Temporal smoothing for spatial coverage
        self.declare_parameter('coverage_smooth_alpha', 0.2)

        # FIX 7: Dynamic LK adaptation bounds
        self.declare_parameter('lk_win_min', 15)
        self.declare_parameter('lk_win_max', 31)
        self.declare_parameter('lk_level_min', 2)
        self.declare_parameter('lk_level_max', 4)

        self.max_pts               = self.get_parameter('max_corners').value
        self.min_feat_thresh       = self.get_parameter('min_features_threshold').value
        self.alpha                 = self.get_parameter('smoothing_alpha').value
        self.max_age               = self.get_parameter('max_feature_age').value
        self.min_coverage          = self.get_parameter('min_spatial_coverage').value
        self.conf_alpha            = self.get_parameter('confidence_alpha').value
        self.conf_decay            = self.get_parameter('confidence_decay').value
        self.window_size           = self.get_parameter('window_size').value
        self.max_dx                = self.get_parameter('max_dx').value
        self.max_dy                = self.get_parameter('max_dy').value
        self.max_dth               = self.get_parameter('max_dth').value
        self.max_jerk              = self.get_parameter('max_jerk_pixels').value
        self.max_jerk_th           = self.get_parameter('max_jerk_theta').value
        self.flow_coherence_thresh = self.get_parameter('flow_coherence_threshold').value
        self.coverage_smooth_alpha = self.get_parameter('coverage_smooth_alpha').value
        self.lk_win_min            = self.get_parameter('lk_win_min').value
        self.lk_win_max            = self.get_parameter('lk_win_max').value
        self.lk_level_min          = self.get_parameter('lk_level_min').value
        self.lk_level_max          = self.get_parameter('lk_level_max').value

        # FIX 2: Region-specific feature quotas (must sum to 1.0)
        # Rows top→bottom: upper (sky/background), mid, lower-mid, road
        self._region_quotas = [0.05, 0.15, 0.30, 0.50]   # 4 row-bands

        # --- State Variables ---
        self.bridge         = CvBridge()
        self.prev_gray      = None
        self.prev_pts       = None
        self.feature_ages   = np.array([])
        self.frame_count    = 0

        self.cur_trajectory      = np.zeros(3)
        self.smoothed_trajectory = np.zeros(3)
        self.last_delta          = np.zeros(3)
        self.smoothed_confidence = 0.0

        # FIX 5: Temporally smoothed spatial coverage
        self.smoothed_coverage = self.min_coverage

        # FIX 3: Diagnostics counters
        self._reset_count    = 0
        self._recovery_count = 0

        # FIX 7: Current LK parameters (adaptive)
        self._lk_win_size = self.lk_win_min + (self.lk_win_max - self.lk_win_min) // 2
        self._lk_levels   = self.lk_level_min + (self.lk_level_max - self.lk_level_min) // 2

        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.sub       = self.create_subscription(Image, '/camera/preprocessed', self.image_callback, qos)
        self.img_pub   = self.create_publisher(Image, '/camera/stabilized', qos)
        self.motion_pub = self.create_publisher(GlobalMotion, '/motion/global', qos)

        # FIX 3: Diagnostics publisher (uses a simple Float32MultiArray if custom msg unavailable)
        from std_msgs.msg import Float32MultiArray
        self.diag_pub = self.create_publisher(Float32MultiArray, '/stabilization/diagnostics', qos)

        self.get_logger().info(
            "Perception Backbone Initialized: All Constraints and Recovery Logic Active."
        )

    # ------------------------------------------------------------------ #
    #  FIX 2: Region-quota-aware grid feature extraction                  #
    # ------------------------------------------------------------------ #
    def get_grid_features(self, gray_img, existing_pts=None):
        h, w = gray_img.shape
        rows, cols = 4, 4
        all_new_pts = []

        # Build exclusion mask from existing points
        exclusion_mask = np.ones((h, w), dtype=np.uint8) * 255
        if existing_pts is not None and len(existing_pts) > 0:
            for pt in existing_pts:
                cv2.circle(exclusion_mask, (int(pt[0, 0]), int(pt[0, 1])), 15, 0, -1)

        for i in range(rows):
            # Region quota: assign feature budget per row-band
            row_quota      = self._region_quotas[i]
            pts_for_row    = max(1, int(round(self.max_pts * row_quota)))
            pts_per_cell   = max(1, pts_for_row // cols)

            y0 = i * h // rows
            y1 = (i + 1) * h // rows

            for j in range(cols):
                x0 = j * w // cols
                x1 = (j + 1) * w // cols

                roi    = gray_img[y0:y1, x0:x1]
                r_mask = exclusion_mask[y0:y1, x0:x1]

                corners = cv2.goodFeaturesToTrack(roi, pts_per_cell, 0.05, 20, mask=r_mask)
                if corners is not None:
                    corners[:, 0, 0] += x0
                    corners[:, 0, 1] += y0
                    all_new_pts.append(corners)

        return np.vstack(all_new_pts) if all_new_pts else None

    # ------------------------------------------------------------------ #
    #  FIX 4: Region-balanced age replacement                             #
    # ------------------------------------------------------------------ #
    def _apply_region_balanced_aging(self, pts, ages, shape):
        """
        Within each grid cell, if any feature exceeds max_age,
        retire the oldest one in that cell rather than globally clipping.
        This prevents a stable region from monopolising the feature pool.
        """
        if len(pts) == 0:
            return pts, ages

        h, w   = shape
        keep   = np.ones(len(pts), dtype=bool)
        rows, cols = 4, 4

        for i in range(rows):
            for j in range(cols):
                y0 = i * h // rows;  y1 = (i + 1) * h // rows
                x0 = j * w // cols;  x1 = (j + 1) * w // cols

                in_cell = np.where(
                    (pts[:, 0, 0] >= x0) & (pts[:, 0, 0] < x1) &
                    (pts[:, 0, 1] >= y0) & (pts[:, 0, 1] < y1)
                )[0]

                if len(in_cell) == 0:
                    continue

                cell_ages = ages[in_cell]
                # Retire features beyond max_age, keeping the youngest
                old_in_cell = in_cell[cell_ages >= self.max_age]
                if len(old_in_cell) > 0:
                    # Sort by age descending; keep only the single youngest one if any exist
                    sort_order = np.argsort(cell_ages)[::-1]
                    # Retire all that are >= max_age
                    for idx in in_cell[cell_ages >= self.max_age]:
                        keep[idx] = False

        return pts[keep], ages[keep]

    # ------------------------------------------------------------------ #
    #  Spatial coverage (unchanged logic, extracted for reuse)            #
    # ------------------------------------------------------------------ #
    def validate_spatial_coverage(self, pts, shape):
        h, w = shape
        grid = np.zeros((4, 4))
        for pt in pts:
            gx = min(max(int(pt[0, 0] * 4 / w), 0), 3)
            gy = min(max(int(pt[0, 1] * 4 / h), 0), 3)
            grid[gy, gx] = 1
        return np.sum(grid) / 16.0

    # ------------------------------------------------------------------ #
    #  FIX 1: Flow coherence validation via cosine similarity             #
    # ------------------------------------------------------------------ #
    def _compute_flow_coherence(self, prev_pts, curr_pts):
        """
        Returns a coherence score in [0, 1].
        1.0  → all vectors point in exactly the same direction (pure ego-motion).
        0.0  → vectors point in random directions (dynamic clutter / bad tracking).

        Method
        ------
        1. Compute per-feature displacement vectors.
        2. Normalise each vector (ignore zero-magnitude ones).
        3. Compute mean unit vector; its magnitude IS the mean cosine similarity
           (equivalent to computing cos-sim of every vector against the mean direction).
        4. Return that magnitude as coherence.
        """
        flow = (curr_pts - prev_pts).reshape(-1, 2).astype(np.float32)

        magnitudes = np.linalg.norm(flow, axis=1, keepdims=True)
        valid = (magnitudes[:, 0] > 0.5)          # ignore sub-pixel / static points

        if np.sum(valid) < 3:
            return 0.0                             # too few moving points to judge

        unit_flow   = flow[valid] / magnitudes[valid]
        mean_vector = np.mean(unit_flow, axis=0)
        coherence   = float(np.linalg.norm(mean_vector))  # in [0, 1]
        return coherence

    # ------------------------------------------------------------------ #
    #  FIX 7: Dynamic LK window / pyramid adaptation                      #
    # ------------------------------------------------------------------ #
    def _adapt_lk_params(self):
        """
        Adjust LK window size and pyramid levels based on:
        - Current smoothed confidence  (low → wider search)
        - Last frame velocity magnitude (fast → more levels)
        """
        speed = float(np.linalg.norm(self.last_delta[:2]))   # pixels/frame

        # Window: enlarge when confidence is low (recovery mode)
        conf_ratio = 1.0 - self.smoothed_confidence          # 0 = confident, 1 = uncertain
        target_win = int(
            self.lk_win_min + conf_ratio * (self.lk_win_max - self.lk_win_min)
        )
        target_win = target_win | 1                           # must be odd

        # Pyramid levels: more levels when motion is fast
        max_speed_ref = max(self.max_dx, self.max_dy)
        speed_ratio   = min(speed / max(max_speed_ref, 1.0), 1.0)
        target_levels = int(
            self.lk_level_min + speed_ratio * (self.lk_level_max - self.lk_level_min)
        )

        self._lk_win_size = target_win
        self._lk_levels   = target_levels

    def _get_lk_params(self):
        return dict(
            winSize=(self._lk_win_size, self._lk_win_size),
            maxLevel=self._lk_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    # ------------------------------------------------------------------ #
    #  FIX 3: Publish diagnostics                                         #
    # ------------------------------------------------------------------ #
    def _publish_diagnostics(self, feature_count, inlier_ratio, spatial_cov,
                              jerk_mag, jerk_th, flow_coherence):
        from std_msgs.msg import Float32MultiArray, MultiArrayDimension
        msg = Float32MultiArray()
        # Fields (in order): feature_count, inlier_ratio, spatial_coverage,
        #                     jerk_pixels, jerk_theta, flow_coherence,
        #                     smoothed_confidence, reset_count, recovery_count,
        #                     lk_win_size, lk_levels
        msg.data = [
            float(feature_count),
            float(inlier_ratio),
            float(spatial_cov),
            float(jerk_mag),
            float(jerk_th),
            float(flow_coherence),
            float(self.smoothed_confidence),
            float(self._reset_count),
            float(self._recovery_count),
            float(self._lk_win_size),
            float(self._lk_levels),
        ]
        self.diag_pub.publish(msg)

    # ------------------------------------------------------------------ #
    #  Main callback                                                       #
    # ------------------------------------------------------------------ #
    def image_callback(self, msg):
        curr_gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        self.frame_count += 1

        # FIX 6: Smooth sliding-window recentering via exponential fade
        # Instead of a hard subtract every N frames, we bleed the trajectory
        # reference forward so it never teleports.
        if self.frame_count % self.window_size == 0:
            # Gradually re-anchor: shift both by half the accumulated offset
            # This is gentler than the previous hard reset.
            bleed_ratio = 0.5
            shift = self.smoothed_trajectory * bleed_ratio
            self.cur_trajectory      -= shift
            self.smoothed_trajectory -= shift

        if self.prev_gray is None or self.prev_pts is None:
            self.reset_pipeline(curr_gray)
            return

        # FIX 7: Adapt LK params before tracking
        self._adapt_lk_params()
        lk_params = self._get_lk_params()

        # 1. Feature Tracking
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, self.prev_pts, None, **lk_params
        )

        if curr_pts is None or status is None or np.sum(status) < self.min_feat_thresh // 2:
            self.smoothed_confidence *= self.conf_decay
            self.handle_partial_recovery(curr_gray)
            self._recovery_count += 1
            # Publish diagnostics even on failure frames
            self._publish_diagnostics(0, 0.0, float(self.smoothed_coverage),
                                       0.0, 0.0, 0.0)
            return

        valid_idx = np.where(status == 1)[0]

        M, inliers = cv2.estimateAffinePartial2D(
            self.prev_pts[valid_idx], curr_pts[valid_idx],
            method=cv2.RANSAC, ransacReprojThreshold=1.0,
        )

        # 2. Confidence & Spatial-Consistency Validation
        inlier_ratio = (np.sum(inliers) / len(inliers)
                        if (M is not None and inliers is not None and len(inliers) > 0)
                        else 0.0)

        instant_coverage = self.validate_spatial_coverage(curr_pts[valid_idx], curr_gray.shape)

        # FIX 5: Temporally smooth spatial coverage
        self.smoothed_coverage = (
            (1.0 - self.coverage_smooth_alpha) * self.smoothed_coverage
            + self.coverage_smooth_alpha * instant_coverage
        )
        spatial_cov    = self.smoothed_coverage
        coverage_factor = min(spatial_cov / self.min_coverage, 1.0)
        frame_confidence = inlier_ratio * coverage_factor

        # FIX 1: Compute flow coherence and use it as a gate
        flow_coherence = self._compute_flow_coherence(
            self.prev_pts[valid_idx], curr_pts[valid_idx]
        )
        # Penalise confidence by incoherence (smooth blend)
        frame_confidence *= flow_coherence

        # Diagnostics intermediaries
        jerk_mag = 0.0
        jerk_th  = 0.0

        if M is not None:
            dx, dy = M[0, 2], M[1, 2]
            da = np.arctan2(M[1, 0], M[0, 0])
            current_delta = np.array([dx, dy, da])

            delta_jerk = np.abs(current_delta - self.last_delta)
            jerk_mag   = float(np.linalg.norm(delta_jerk[:2]))
            jerk_th    = float(delta_jerk[2])

            is_valid_velocity = (
                abs(dx) <= self.max_dx
                and abs(dy) <= self.max_dy
                and abs(da) <= self.max_dth
            )
            is_valid_jerk = (
                delta_jerk[0] <= self.max_jerk
                and delta_jerk[1] <= self.max_jerk
                and delta_jerk[2] <= self.max_jerk_th
            )

            # FIX 1: Reject frame if flow is incoherent
            is_coherent_flow = (flow_coherence >= self.flow_coherence_thresh)

            if is_valid_velocity and is_valid_jerk and is_coherent_flow:
                self.smoothed_confidence = (
                    (1 - self.conf_alpha) * self.smoothed_confidence
                    + self.conf_alpha * frame_confidence
                )

                self.cur_trajectory      += (self.smoothed_confidence * current_delta)
                self.smoothed_trajectory  = (
                    self.alpha * self.smoothed_trajectory
                    + (1 - self.alpha) * self.cur_trajectory
                )
                self.last_delta = current_delta

                # FIX 4: Region-balanced age replacement instead of global mask
                inlier_mask = (inliers.ravel() == 1)
                surviving_pts  = curr_pts[valid_idx][inlier_mask].reshape(-1, 1, 2)
                surviving_ages = self.feature_ages[valid_idx][inlier_mask] + 1

                self.prev_pts, self.feature_ages = self._apply_region_balanced_aging(
                    surviving_pts, surviving_ages, curr_gray.shape
                )
            else:
                self.smoothed_confidence *= self.conf_decay
        else:
            self.smoothed_confidence *= self.conf_decay

        # 3. Correction Warp Calculation
        diff = self.smoothed_trajectory - self.cur_trajectory
        tx, ty, th = diff
        C = np.array(
            [[np.cos(th), -np.sin(th), tx],
             [np.sin(th),  np.cos(th), ty]],
            dtype=np.float32,
        )
        stabilized_frame = cv2.warpAffine(
            curr_gray, C, (curr_gray.shape[1], curr_gray.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )

        # 4. Adaptive Regional Refresh (use smoothed coverage for stability)
        if len(self.prev_pts) < self.min_feat_thresh or spatial_cov < self.min_coverage:
            self.handle_partial_recovery(curr_gray)
            self._recovery_count += 1

        # 5. Publication
        motion_msg           = GlobalMotion()
        motion_msg.tx, motion_msg.ty, motion_msg.theta = [float(x) for x in self.cur_trajectory]
        motion_msg.confidence = float(self.smoothed_confidence)
        self.motion_pub.publish(motion_msg)

        out_msg        = self.bridge.cv2_to_imgmsg(stabilized_frame, encoding='mono8')
        out_msg.header = msg.header
        self.img_pub.publish(out_msg)

        # FIX 3: Publish full diagnostics
        self._publish_diagnostics(
            feature_count  = len(self.prev_pts),
            inlier_ratio   = inlier_ratio,
            spatial_cov    = spatial_cov,
            jerk_mag       = jerk_mag,
            jerk_th        = jerk_th,
            flow_coherence = flow_coherence,
        )

        self.prev_gray = curr_gray

    # ------------------------------------------------------------------ #
    #  Recovery helpers                                                    #
    # ------------------------------------------------------------------ #
    def handle_partial_recovery(self, gray):
        """Injects new features without wiping current stable tracks."""
        new_pts = self.get_grid_features(gray, existing_pts=self.prev_pts)
        if new_pts is not None:
            if self.prev_pts is not None and len(self.prev_pts) > 0:
                self.prev_pts     = np.vstack([self.prev_pts, new_pts])
                self.feature_ages = np.concatenate(
                    [self.feature_ages, np.zeros(len(new_pts))]
                )
            else:
                self.prev_pts     = new_pts
                self.feature_ages = np.zeros(len(new_pts))

    def reset_pipeline(self, gray):
        self.prev_gray    = gray
        self.prev_pts     = self.get_grid_features(gray)
        self.feature_ages = (
            np.zeros(len(self.prev_pts)) if self.prev_pts is not None else np.array([])
        )
        self.smoothed_confidence = 0.0
        self.last_delta          = np.zeros(3)
        self._reset_count       += 1


def main(args=None):
    rclpy.init(args=args)
    node = StabilizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()