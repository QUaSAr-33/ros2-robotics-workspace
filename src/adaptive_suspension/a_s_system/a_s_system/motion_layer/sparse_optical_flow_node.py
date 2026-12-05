import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from scipy.spatial import KDTree
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from std_msgs.msg import Float32MultiArray
from custom_interfaces.msg import GlobalMotion, FeatureMotion, FeatureMotionArray

class SparseOpticalFlowNode(Node):

    def __init__(self):
        super().__init__('sparse_optical_flow_node')

        self.declare_parameters(
            namespace='',
            parameters=[
                ('camera_height', 0.5), ('camera_tilt', 0.15), ('focal_length', 620.0),
                ('max_features', 220), ('road_roi_top', 0.45),
                ('manifold_lambda', 0.3),      # Global smoothness
                ('diffusion_coefficient', 0.1), 
                ('physical_accel_limit', 0.6),  
                ('min_feature_dist', 25.0),     # True Spatial Rejection Threshold
            ]
        )

        self.bridge = CvBridge()
        self.prev_gray = None
        self.prev_pts = None

        # Manifold State Arrays (Synchronized Set)
        self.f_ages = np.array([], dtype=np.uint16)
        self.f_vels = np.zeros((0, 2), dtype=np.float32)
        self.f_fields = np.zeros((0, 6), dtype=np.float32)
        self.f_dot = np.zeros((0, 6), dtype=np.float32)
        self.f_ddot = np.zeros((0, 6), dtype=np.float32)
        self.f_origins = np.zeros((0, 2), dtype=np.float32)
        self.f_predictability = np.zeros(0, dtype=np.float32)

        qos = rclpy.qos.QoSProfile(reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT, 
                                   history=rclpy.qos.HistoryPolicy.KEEP_LAST, depth=10)
        self.image_sub = self.create_subscription(Image, '/camera/stabilized', self.image_callback, qos)
        self.feature_pub = self.create_publisher(FeatureMotionArray, '/motion/features', qos)
        self.diag_pub = self.create_publisher(Float32MultiArray, '/motion/manifold_diagnostics', qos)

        self.get_logger().info("v7.1 Engine: Physics-Aware Graph & Explicit Spatial Rejection - Online.")

    def optimize_global_manifold(self, pts, observed_fields):
        """Solves (I + λL)F = F_obs with Physics-Aware Weights."""
        n = len(pts)
        if n < 15: return observed_fields
        tree = KDTree(pts)
        lambd = self.get_parameter('manifold_lambda').value
        
        rows, cols, data = [], [], []
        for i in range(n):
            dists, idxs = tree.query(pts[i], k=8)
            
            # Physics-Aware Weighting: 
            # Combine Spatial distance with Frobenius similarity of observed fields
            Fi = observed_fields[i, [0,1,3,4]].reshape(2,2)
            weights = []
            for j, d in zip(idxs, dists):
                Fj = observed_fields[j, [0,1,3,4]].reshape(2,2)
                # Structural Similarity (Frobenius)
                structural_sim = np.exp(-np.linalg.norm(Fi - Fj))
                spatial_sim = np.exp(-d / (np.mean(dists) + 1e-6))
                weights.append(structural_sim * spatial_sim)
            
            weights = np.array(weights)
            weights /= (np.sum(weights) + 1e-9)
            
            for j, w in zip(idxs, weights):
                if i == j: data.append(1.0)
                else: data.append(-w)
                rows.append(i); cols.append(j)

        L = csr_matrix((data, (rows, cols)), shape=(n, n))
        A_opt = csr_matrix(np.eye(n)) + lambd * L
        optimized_fields = np.zeros_like(observed_fields)
        for dim in range(6):
            optimized_fields[:, dim] = spsolve(A_opt, observed_fields[:, dim])
        return optimized_fields

    def transport_manifold(self):
        F, vF, aF = self.f_fields, self.f_dot, self.f_ddot
        limit = self.get_parameter('physical_accel_limit').value
        F_next = F + vF + 0.5 * np.clip(aF, -limit, limit)
        # Manifold Stability constraints
        F_next[:, [0, 1, 3, 4]] = np.clip(F_next[:, [0, 1, 3, 4]], -1.6, 1.6)
        return F_next

    def image_callback(self, msg):
        curr_gray = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        h, w = curr_gray.shape
        if self.prev_gray is None or self.prev_pts is None:
            self.reset_pipeline(curr_gray); return

        n_prev = len(self.prev_pts)
        y = self.prev_pts[:, 0, 1]
        scales = 1.0 / (self.get_parameter('camera_height').value / 
                       np.sin(0.15 + np.arctan((y - h/2)/620.0)) + 1e-6)

        # PDE-Transported Prediction
        if n_prev > 0 and len(self.f_fields) == n_prev:
            pred_F = self.transport_manifold()
            delta = (self.prev_pts[:, 0, :] - self.f_origins) / (scales[:, np.newaxis] + 1e-6)
            vx = pred_F[:,0]*delta[:,0] + pred_F[:,1]*delta[:,1] + pred_F[:,2]
            vy = pred_F[:,3]*delta[:,0] + pred_F[:,4]*delta[:,1] + pred_F[:,5]
            v_guess = np.column_stack([vx, vy]) * scales[:, np.newaxis]
        else:
            v_guess = self.f_vels if len(self.f_vels) == n_prev else np.zeros((n_prev, 2))

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, self.prev_pts, 
                                                       (self.prev_pts + v_guess.reshape(-1,1,2)).astype(np.float32), 
                                                       flags=cv2.OPTFLOW_USE_INITIAL_FLOW, winSize=(21,21))

        if curr_pts is None: self.handle_partial_recovery(curr_gray); return
        v_idx = np.where(status.flatten() == 1)[0]
        if len(v_idx) < 12: self.handle_partial_recovery(curr_gray); return

        # Synchronous Atomic Pruning
        self.f_ages = self.f_ages[v_idx]; self.f_fields = self.f_fields[v_idx]
        self.f_dot = self.f_dot[v_idx]; self.f_ddot = self.f_ddot[v_idx]
        self.f_origins = self.f_origins[v_idx]; self.f_vels = self.f_vels[v_idx]
        self.f_predictability = self.f_predictability[v_idx]
        self.prev_pts = self.prev_pts[v_idx]

        pts_c = curr_pts[v_idx].reshape(-1, 2)
        obs_v = pts_c - self.prev_pts.reshape(-1, 2)
        
        # Physics-Aware Regularization
        raw_F = self.solve_local_affine(pts_c, obs_v, scales[v_idx])
        opt_F = self.optimize_global_manifold(pts_c, raw_F)

        # Dynamic Update
        vF_new = opt_F - self.f_fields
        self.f_ddot = (vF_new - self.f_dot)
        self.f_dot = 0.8 * vF_new + 0.2 * self.f_dot
        self.f_fields = opt_F
        
        manifold_error = np.linalg.norm(v_guess[v_idx] - obs_v, axis=1)
        self.f_predictability = 0.8 * self.f_predictability + 0.2 * manifold_error
        
        # Output Generation
        out_msg = FeatureMotionArray()
        out_msg.header = msg.header
        for i in range(len(pts_c)):
            f = FeatureMotion()
            f.x, f.y = float(pts_c[i][0]), float(pts_c[i][1])
            f.dx, f.dy = float(obs_v[i][0]), float(obs_v[i][1])
            # v7.1: Confidence includes structural regularization penalty
            f.confidence = float(1.0 / (1.0 + manifold_error[i] + 0.15*np.linalg.norm(opt_F[i] - raw_F[i])))
            out_msg.features.append(f)
        
        self.feature_pub.publish(out_msg)

        self.prev_pts = pts_c.reshape(-1, 1, 2)
        self.f_origins = pts_c.copy()
        self.f_vels = obs_v
        self._publish_diagnostics(opt_F, manifold_error)
        self.prev_gray = curr_gray
        if len(self.prev_pts) < 150: self.handle_partial_recovery(curr_gray)

    def solve_local_affine(self, pts, vels, scales):
        n = len(pts)
        f = np.zeros((n, 6), dtype=np.float32)
        tree = KDTree(pts)
        for i in range(n):
            idxs = tree.query_ball_point(pts[i], r=65.0)
            if len(idxs) < 8: continue
            rel = pts[idxs] - pts[i]
            A = np.column_stack([rel, np.ones(len(idxs))])
            T = vels[idxs] / (scales[idxs, np.newaxis] + 1e-6)
            pinv = np.linalg.pinv(A.T @ A + np.eye(3) * 1e-3)
            f[i, 0:3], f[i, 3:6] = pinv @ (A.T @ T[:, 0]), pinv @ (A.T @ T[:, 1])
        return f

    def _publish_diagnostics(self, fields, errors):
        msg = Float32MultiArray()
        msg.data = [float(np.mean(errors)), float(np.linalg.norm(fields)), 
                    float(np.mean(self.f_dot)), float(len(self.prev_pts))]
        self.diag_pub.publish(msg)

    def _zeros_state(self, n):
        return (np.zeros(n, dtype=np.uint16), np.zeros((n, 2), dtype=np.float32), 
                np.zeros((n, 6), dtype=np.float32), np.zeros((n, 6), dtype=np.float32),
                np.zeros((n, 6), dtype=np.float32), np.zeros((n, 2), dtype=np.float32),
                np.zeros(n, dtype=np.float32))

    def handle_partial_recovery(self, gray):
        top = int(gray.shape[0] * self.get_parameter('road_roi_top').value)
        # [1] Explicit Spatial KDTree Rejection
        raw_new = cv2.goodFeaturesToTrack(gray, 220, 0.02, 30)
        if raw_new is None: return

        # Region & Distance Filtering
        min_dist = self.get_parameter('min_feature_dist').value
        filtered_new = []
        
        # Build tree of existing features for rejection
        existing_tree = None
        if self.prev_pts is not None and len(self.prev_pts) > 0:
            existing_tree = KDTree(self.prev_pts.reshape(-1, 2))

        for pt in raw_new[:, 0, :]:
            # ROI Check
            if pt[1] < top: continue
            # Distance rejection against existing features
            if existing_tree:
                d, _ = existing_tree.query(pt)
                if d < min_dist: continue
            # Distance rejection against ALREADY accepted new features (local clustering)
            if filtered_new:
                new_tree = KDTree(filtered_new)
                d_new, _ = new_tree.query(pt)
                if d_new < min_dist: continue
            
            filtered_new.append(pt)

        if not filtered_new: return
        new_pts = np.array(filtered_new, dtype=np.float32).reshape(-1, 1, 2)
        n = len(new_pts)
        ages, vels, fields, dot, ddot, origins, pred = self._zeros_state(n)
        origins[:] = new_pts[:, 0, :]
        
        if self.prev_pts is not None and len(self.prev_pts) > 0:
            self.prev_pts = np.vstack([self.prev_pts, new_pts])
            self.f_ages = np.concatenate([self.f_ages, ages])
            self.f_vels = np.vstack([self.f_vels, vels])
            self.f_fields = np.vstack([self.f_fields, fields])
            self.f_dot = np.vstack([self.f_dot, dot])
            self.f_ddot = np.vstack([self.f_ddot, ddot])
            self.f_origins = np.vstack([self.f_origins, origins])
            self.f_predictability = np.concatenate([self.f_predictability, pred])
        else: self.reset_pipeline(gray)

    def reset_pipeline(self, gray):
        top = int(gray.shape[0] * self.get_parameter('road_roi_top').value)
        m = np.zeros_like(gray); m[top:, :] = 255
        self.prev_gray = gray
        self.prev_pts = cv2.goodFeaturesToTrack(gray, 220, 0.02, 30, mask=m)
        if self.prev_pts is not None:
            n = len(self.prev_pts)
            (self.f_ages, self.f_vels, self.f_fields, self.f_dot, 
             self.f_ddot, self.f_origins, self.f_predictability) = self._zeros_state(n)
            self.f_origins[:] = self.prev_pts[:, 0, :]

def main(args=None):
    rclpy.init(args=args)
    node = SparseOpticalFlowNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()