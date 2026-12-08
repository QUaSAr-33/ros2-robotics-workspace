import rclpy
from rclpy.node import Node
import numpy as np
import cv2
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from custom_interfaces.msg import FeatureMotionArray, FeatureMotion
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import splu

class GroundFlowModelingNode(Node):
    """
    Spatiotemporal Vector-Manifold Engine — Research Grade v22.0
    [THE COMPATIBILITY LEAP]:
    1. QoS ALIGNMENT: Implements BEST_EFFORT reliability to match high-frequency 
       optical flow publishers, preventing connection silent-drops.
    2. VON MISES ENERGY FIELDS: Computes the continuous structural stress surface 
       across the triangulated manifold.
    3. EXACT DIRICHLET PARTITIONING: Zero-drift constraints at the horizon.
    4. BARYCENTRIC ADVECTION: Persistent temporal state transport.
    """

    def __init__(self):
        super().__init__('ground_flow_modeling_node')

        self.declare_parameters(namespace='', parameters=[
            ('camera_height', 0.5), ('camera_tilt', 0.15), ('focal_length', 620.0),
            ('material_density', 3.5), ('youngs_modulus', 2500.0),
            ('poissons_ratio', 0.3), ('damping_alpha', 0.2), ('damping_beta', 0.1),
            ('dt', 0.033), ('horizon_anchor_z', 8.0)
        ])

        # Newmark-Beta solver constants
        self.gamma, self.beta = 0.5, 0.25
        self.dt = self.get_parameter('dt').value

        # --- Persistent Continuum State ---
        self.u, self.v, self.a = None, None, None 
        self.pts_prev, self.tri_prev, self.tree_prev = None, None, None

        # --- QoS Configuration [FIXED] ---
        # Matching BEST_EFFORT allows connection to high-speed vision nodes
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.manifold_sub = self.create_subscription(
            FeatureMotionArray, '/motion/features', self.manifold_callback, qos)
        
        self.residual_pub = self.create_publisher(FeatureMotionArray, '/geometry/ground_residuals', 10)
        self.diag_pub = self.create_publisher(Float32MultiArray, '/geometry/terrain_physics', 10)
        
        # --- Visualization Publisher ---
        self.image_pub = self.create_publisher(Image, '/geometry/stress_visualization', 10)
        self.bridge = CvBridge()

        self.get_logger().info("v22.0 Engine: QoS-Compatible Elastodynamics — Online.")

    def pixel_to_metric(self, pts):
        f, h, tilt = [self.get_parameter(p).value for p in ['focal_length', 'camera_height', 'camera_tilt']]
        y_c, x_c = pts[:, 1] - 240.0, pts[:, 0] - 320.0
        theta = tilt + np.arctan(y_c / f)
        z = h / (np.sin(theta) + 1e-6)
        return np.column_stack([(x_c * z) / f, z * np.cos(theta)])

    def assemble_fem_system(self, pts, n):
        tri = Delaunay(pts)
        rho, E, nu = [self.get_parameter(p).value for p in ['material_density', 'youngs_modulus', 'poissons_ratio']]
        D = (E / (1 - nu**2)) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])
        
        K = lil_matrix((2*n, 2*n)); M = lil_matrix((2*n, 2*n))
        m_mat = (rho / 12.0) * np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]])
        B_list = []

        for nodes in tri.simplices:
            coords = pts[nodes]
            area = abs(np.linalg.det(np.vstack([np.ones(3), coords.T]))) / 2.0
            b, c = coords[[1,2,0], 1] - coords[[2,0,1], 1], coords[[2,0,1], 0] - coords[[1,2,0], 0]
            B = (1.0/(2.0*area)) * np.array([[b[0],0,b[1],0,b[2],0],[0,c[0],0,c[1],0,c[2]],[c[0],b[0],c[1],b[1],c[2],b[2]]])
            B_list.append(B)
            ke = B.T @ D @ B * area
            dofs = np.concatenate([nodes*2, nodes*2+1])
            for i in range(6):
                for j in range(6):
                    K[dofs[i], dofs[j]] += ke[i,j]
                    if i < 3 and j < 3:
                        M[nodes[i]*2, nodes[j]*2] += m_mat[i,j] * area
                        M[nodes[i]*2+1, nodes[j]*2+1] += m_mat[i,j] * area

        return M.tocsc(), K.tocsc(), tri, B_list, D

    def manifold_callback(self, msg):
        if len(msg.features) < 15: return
        n = len(msg.features)
        pix = np.array([[f.x, f.y] for f in msg.features])
        obs_v = np.array([[f.dx, f.dy] for f in msg.features]).flatten('F')
        pts_m = self.pixel_to_metric(pix)

        # 1. Barycentric Transport
        u_p = np.zeros(2*n); v_p = np.zeros(2*n); a_p = np.zeros(2*n)
        if self.pts_prev is not None:
            combined = np.column_stack([self.u.reshape(2,-1).T, self.v.reshape(2,-1).T, self.a.reshape(2,-1).T])
            idx = self.tri_prev.find_simplex(pts_m)
            for i, smp in enumerate(idx):
                if smp == -1:
                    _, nbr = self.tree_prev.query(pts_m[i])
                    val = combined[nbr]
                else:
                    b = self.tri_prev.transform[smp, :2].dot(pts_m[i] - self.tri_prev.transform[smp, 2])
                    w = np.array([b[0], b[1], 1 - b.sum()])
                    nodes = self.tri_prev.simplices[smp]
                    val = w[0]*combined[nodes[0]] + w[1]*combined[nodes[1]] + w[2]*combined[nodes[2]]
                u_p[i], u_p[i+n], v_p[i], v_p[i+n], a_p[i], a_p[i+n] = val[0], val[1], val[2], val[3], val[4], val[5]

        # 2. Partitioned Solver
        M, K, tri, B_list, D = self.assemble_fem_system(pts_m, n)
        C = self.get_parameter('damping_alpha').value * M + self.get_parameter('damping_beta').value * K
        
        horizon = self.get_parameter('horizon_anchor_z').value
        free = [d for d in range(2*n) if pts_m[d//2, 1] < horizon]
        K_eff = M + self.gamma*self.dt*C + self.beta*self.dt**2*K
        rhs = obs_v - C @ v_p - K @ u_p
        
        try:
            a_n = np.zeros(2*n); a_n[free] = splu(K_eff[free,:][:,free]).solve(rhs[free])
            u_n = u_p + self.dt*v_p + (0.5-self.beta)*self.dt**2*a_n
            v_n = v_p + self.dt*((1-self.gamma)*a_p + self.gamma*a_n)
        except: u_n, v_n, a_n = u_p, v_p, a_p

        # 3. Energy surface (Von Mises)
        node_v_mises = np.zeros(n); counts = np.zeros(n)
        for idx, nodes in enumerate(tri.simplices):
            u_el = u_n[np.concatenate([nodes*2, nodes*2+1])]
            sigma = D @ (B_list[idx] @ u_el)
            vm = np.sqrt(sigma[0]**2 - sigma[0]*sigma[1] + sigma[1]**2 + 3*sigma[2]**2)
            for node in nodes: node_v_mises[node] += vm; counts[node] += 1
        node_v_mises /= (counts + 1e-6)

        # 4. Results
        out_msg = FeatureMotionArray()
        v_view = v_n.reshape(2, n).T
        for i in range(n):
            f = FeatureMotion()
            f.x, f.y, f.dx, f.dy = float(pix[i,0]), float(pix[i,1]), float(v_view[i,0]), float(v_view[i,1])
            f.magnitude = float(node_v_mises[i])
            f.confidence = float(np.clip(1.0 - node_v_mises[i]/2500.0, 0, 1))
            out_msg.features.append(f)

        self.u, self.v, self.a = u_n, v_n, a_n
        self.pts_prev, self.tri_prev, self.tree_prev = pts_m, tri, cKDTree(pts_m)
        self.residual_pub.publish(out_msg)
        
        diag = Float32MultiArray()
        diag.data = [float(np.mean(node_v_mises)), float(np.max(np.abs(a_n))), float(n)]
        self.diag_pub.publish(diag)

        # --- Visualization for rqt_image_view ---
        vis_img = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Draw Delaunay mesh
        for simplex in tri.simplices:
            pt1 = (int(pix[simplex[0], 0]), int(pix[simplex[0], 1]))
            pt2 = (int(pix[simplex[1], 0]), int(pix[simplex[1], 1]))
            pt3 = (int(pix[simplex[2], 0]), int(pix[simplex[2], 1]))
            cv2.line(vis_img, pt1, pt2, (50, 50, 50), 1)
            cv2.line(vis_img, pt2, pt3, (50, 50, 50), 1)
            cv2.line(vis_img, pt3, pt1, (50, 50, 50), 1)

        # Normalize stress for heatmap coloring
        vm_max = float(np.max(node_v_mises)) if np.max(node_v_mises) > 0 else 1.0
        
        for i in range(n):
            px, py = int(pix[i, 0]), int(pix[i, 1])
            
            # Heatmap color: Blue (low stress) to Red (high stress)
            ratio = np.clip(node_v_mises[i] / vm_max, 0, 1)
            color = (0, int((1 - ratio) * 255), int(ratio * 255))
            
            # Draw Node
            cv2.circle(vis_img, (px, py), 4, color, -1)
            
            # Draw Velocity vector (Green)
            vx, vy = int(v_view[i, 0] * 50.0), int(v_view[i, 1] * 50.0)
            cv2.line(vis_img, (px, py), (px + vx, py + vy), (0, 255, 0), 1)

        # Convert to ROS Image message and publish
        img_msg = self.bridge.cv2_to_imgmsg(vis_img, encoding="bgr8")
        self.image_pub.publish(img_msg)

def main(args=None):
    rclpy.init(args=args)
    node = GroundFlowModelingNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()