import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import message_filters

# TF2 for future Ego-Motion Compensation
from tf2_ros import Buffer, TransformListener

import cv2
import math
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

class TrackState:
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    DELETED = 4

class KalmanTracker:
    def __init__(self, bbox_geom, feature_hist, confidence):
        self.x = np.array([
            [bbox_geom[0]], [bbox_geom[1]], [bbox_geom[2]], [bbox_geom[3]], 
            [0.0], [0.0], [0.0], [0.0]
        ])
        
        self.H = np.zeros((4, 8))
        for i in range(4):
            self.H[i, i] = 1.0
            
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 1000.0  # High initial velocity uncertainty
        
        # 7. Bounding Box Velocity Smoothing: Higher baseline noise for w/h
        self.R_base = np.diag([1.0, 1.0, 10.0, 10.0])
        
        # Base Process Noise
        self.Q_base = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001, 0.0001])

        # 5. & 6. Lifecycle and Appearance State
        self.state = TrackState.TENTATIVE
        self.hits = 1
        self.time_since_update = 0
        self.feature_hist = feature_hist  # Appearance embedding
        self.confidence = confidence

    def predict(self, dt):
        """2. Dynamic dt and Dynamic Q Matrix Prediction"""
        F = np.eye(8)
        for i in range(4):
            F[i, i + 4] = dt

        # Scale Process Noise by dt
        Q_dynamic = self.Q_base * dt

        self.x = np.dot(F, self.x)
        self.P = np.dot(np.dot(F, self.P), F.T) + Q_dynamic
        
        self.x[2, 0] = max(1.0, self.x[2, 0])
        self.x[3, 0] = max(1.0, self.x[3, 0])
        
        self.time_since_update += 1
        return self.x[:4].flatten()

    def compute_mahalanobis(self, measurement, confidence):
        """3. Adaptive Measurement Noise (R) based on YOLO Confidence"""
        # Lower confidence = Higher measurement uncertainty
        R_adaptive = self.R_base / max(0.05, confidence)
        
        z = np.array(measurement).reshape(4, 1)
        y = z - np.dot(self.H, self.x)
        
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + R_adaptive
        S_inv = np.linalg.inv(S)
        
        return float(np.dot(y.T, np.dot(S_inv, y)))

    def update(self, measurement, feature_hist, confidence):
        """Updates Kinematics and Appearance State"""
        R_adaptive = self.R_base / max(0.05, confidence)
        
        z = np.array(measurement).reshape(4, 1)
        y = z - np.dot(self.H, self.x)
        
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + R_adaptive
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        self.x = self.x + np.dot(K, y)
        I = np.eye(8)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)
        
        # Exponential moving average for appearance features
        cv2.normalize(feature_hist, feature_hist, 0, 1, cv2.NORM_MINMAX)
        self.feature_hist = 0.8 * self.feature_hist + 0.2 * feature_hist
        
        self.confidence = confidence
        self.time_since_update = 0
        self.hits += 1
        
        # Lifecycle Transition
        if self.state == TrackState.TENTATIVE and self.hits >= 3:
            self.state = TrackState.CONFIRMED
        elif self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED

    def mark_missed(self, decay_rate, min_conf):
        """4. Bounded Confidence Decay during occlusion"""
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.DELETED
        elif self.time_since_update > 0:
            self.state = TrackState.LOST
            
        self.confidence = max(min_conf, self.confidence * decay_rate)


def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-5)

def center_to_corners(geom):
    return [geom[0] - geom[2]/2, geom[1] - geom[3]/2, geom[0] + geom[2]/2, geom[1] + geom[3]/2]

def extract_color_histogram(cv_image, bounds):
    """5. Classical ReID: Extract normalized HSV histogram from bounding box."""
    h, w = cv_image.shape[:2]
    x1 = max(0, int(bounds[0]))
    y1 = max(0, int(bounds[1]))
    x2 = min(w, int(bounds[2]))
    y2 = min(h, int(bounds[3]))
    
    # FIX: Return a uniform valid histogram to prevent NaN in Bhattacharyya distance
    if x2 <= x1 or y2 <= y1:
        dummy_hist = np.ones((16, 1), dtype=np.float32)
        cv2.normalize(dummy_hist, dummy_hist, 0, 1, cv2.NORM_MINMAX)
        return dummy_hist
        
    roi = cv_image[y1:y2, x1:x2]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    hist = cv2.calcHist([hsv_roi], [0], None, [16], [0, 180])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


class TrackingNode(Node):
    def __init__(self):
        super().__init__('tracking_node')

        self.declare_parameter('max_age', 15)
        self.declare_parameter('n_init', 3)
        self.declare_parameter('iou_cost_weight', 50.0)
        self.declare_parameter('appearance_weight', 100.0)
        self.declare_parameter('mahalanobis_gate', 13.28) 
        self.declare_parameter('confidence_decay_rate', 0.9)
        self.declare_parameter('min_confidence', 0.1)

        self.max_age = self.get_parameter('max_age').value
        self.n_init = self.get_parameter('n_init').value
        self.iou_weight = self.get_parameter('iou_cost_weight').value
        self.app_weight = self.get_parameter('appearance_weight').value
        self.maha_gate = self.get_parameter('mahalanobis_gate').value
        self.conf_decay = self.get_parameter('confidence_decay_rate').value
        self.min_conf = self.get_parameter('min_confidence').value

        self.bridge = CvBridge()
        self.tracks = {}
        self.next_track_id = 0
        self.last_msg_time = None

        # 8. Ego-Motion Compensation Foundation
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        self.image_sub = message_filters.Subscriber(self, Image, '/camera/image_raw', qos_profile=qos)
        self.det_sub = message_filters.Subscriber(self, Detection2DArray, '/vision/detections', qos_profile=qos)
        
        self.ts = message_filters.ApproximateTimeSynchronizer([self.image_sub, self.det_sub], 10, 0.1)
        self.ts.registerCallback(self.sync_callback)

        self.pub_tracks = self.create_publisher(Detection2DArray, '/vision/tracks', qos)
        self.pub_viz = self.create_publisher(Image, '/vision/debug/tracks', qos)

        self.get_logger().info("Advanced State-Machine Tracker Started")

    def sync_callback(self, img_msg, det_msg):
        current_time = rclpy.time.Time.from_msg(img_msg.header.stamp)
        dt = (current_time.nanoseconds - self.last_msg_time.nanoseconds) / 1e9 if self.last_msg_time else 0.033
        dt = max(0.01, min(dt, 1.0))
        self.last_msg_time = current_time

        try:
            cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        except CvBridgeError:
            return

        # 8. Placeholder for SLAM TF Lookup (To be used when projecting to 3D later)
        # try:
        #     trans = self.tf_buffer.lookup_transform('map', img_msg.header.frame_id, current_time)
        # except Exception:
        #     pass

        current_detections = self.extract_detections(det_msg, cv_image)
        self.associate_tracks(current_detections, dt)
        self.remove_stale_tracks()
        self.publish_tracks(det_msg.header)

        if self.pub_viz.get_subscription_count() > 0:
            self.publish_debug(cv_image, img_msg.header)

    def extract_detections(self, det_msg, cv_image):
        detections = []
        for det in det_msg.detections:
            if not det.results: continue
            
            geom = [det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.size_x, det.bbox.size_y]
            bounds = center_to_corners(geom)
            hist = extract_color_histogram(cv_image, bounds)
            
            detections.append({
                'geom': geom, 'bounds': bounds, 'bbox_msg': det.bbox,
                'class_name': det.results[0].hypothesis.class_id,
                'confidence': det.results[0].hypothesis.score,
                'feature_hist': hist
            })
        return detections

    def associate_tracks(self, detections, dt):
        track_ids = [tid for tid, t in self.tracks.items() if t.state != TrackState.DELETED]
        predicted_geoms = []
        
        for tid in track_ids:
            predicted_geoms.append(self.tracks[tid].predict(dt))
            self.tracks[tid].mark_missed(self.conf_decay, self.min_conf)

        if not detections: return

        cost_matrix = np.full((len(track_ids), len(detections)), 1e5)

        for t, tid in enumerate(track_ids):
            track = self.tracks[tid]
            pred_bounds = center_to_corners(predicted_geoms[t])
            
            for d, det in enumerate(detections):
                if track.class_name != det['class_name']: continue
                
                maha_dist = track.compute_mahalanobis(det['geom'], det['confidence'])
                if maha_dist > self.maha_gate: continue
                
                iou_cost = (1.0 - compute_iou(pred_bounds, det['bounds'])) * self.iou_weight
                
                # 5. Appearance Cost (Bhattacharyya distance: 0 = identical, 1 = completely different)
                app_dist = cv2.compareHist(track.feature_hist, det['feature_hist'], cv2.HISTCMP_BHATTACHARYYA)
                app_cost = app_dist * self.app_weight
                
                cost_matrix[t, d] = maha_dist + iou_cost + app_cost
        cost_matrix = np.nan_to_num(cost_matrix, nan=1e5, posinf=1e5, neginf=1e5)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched_dets = set()

        for t, d in zip(row_ind, col_ind):
            if cost_matrix[t, d] >= 1e5: continue
            
            tid = track_ids[t]
            det = detections[d]
            
            self.tracks[tid].update(det['geom'], det['feature_hist'], det['confidence'])
            self.tracks[tid].bounds = det['bounds']
            self.tracks[tid].bbox_msg = det['bbox_msg']
            matched_dets.add(d)

        for d, det in enumerate(detections):
            if d not in matched_dets:
                new_trk = KalmanTracker(det['geom'], det['feature_hist'], det['confidence'])
                new_trk.bounds = det['bounds']
                new_trk.bbox_msg = det['bbox_msg']
                new_trk.class_name = det['class_name']
                self.tracks[self.next_track_id] = new_trk
                self.next_track_id += 1

    def remove_stale_tracks(self):
        for tid in list(self.tracks.keys()):
            if self.tracks[tid].time_since_update > self.max_age or self.tracks[tid].state == TrackState.DELETED:
                del self.tracks[tid]

    def publish_tracks(self, header):
        track_array_msg = Detection2DArray(header=header)

        for tid, track in self.tracks.items():
            # 6. Lifecycle Filter: Only publish CONFIRMED or recently LOST tracks
            if track.state == TrackState.TENTATIVE or (track.state == TrackState.LOST and track.time_since_update > 5):
                continue 

            msg = Detection2D(header=header, bbox=track.bbox_msg)
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = f"{track.class_name}|{tid}"
            hypothesis.hypothesis.score = track.confidence
            
            hypothesis.pose.pose.position.x = float(track.x[4][0])
            hypothesis.pose.pose.position.y = float(track.x[5][0])
            
            msg.results.append(hypothesis)
            track_array_msg.detections.append(msg)

        self.pub_tracks.publish(track_array_msg)

    def publish_debug(self, cv_image, header):
        for tid, track in self.tracks.items():
            if track.state == TrackState.TENTATIVE: continue
            
            box = track.bounds
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            
            # Color logic based on lifecycle state
            color = (0, 165, 255) if track.state == TrackState.LOST else (0, 255, 0)
            cv2.rectangle(cv_image, (x1, y1), (x2, y2), color, 2)
            
            cx, cy = int(track.x[0][0]), int(track.x[1][0])
            cv2.circle(cv_image, (cx, cy), 4, (0, 0, 255), -1)
            
            label = f"{track.class_name}|{tid} ({track.confidence:.2f})"
            cv2.putText(cv_image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        try:
            out_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
            out_msg.header = header
            self.pub_viz.publish(out_msg)
        except CvBridgeError:
            pass

def main(args=None):
    rclpy.init(args=args)
    try:
        node = TrackingNode()
        rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if 'node' in locals(): node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()