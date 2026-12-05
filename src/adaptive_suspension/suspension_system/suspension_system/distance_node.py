import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np

class DistanceNode(Node):
    def __init__(self):
        super().__init__('distance_node')
        
        # Node parameters
        self.declare_parameter('camera_height_cm', 50.0)
        self.declare_parameter('detection_zone_distance_cm', 50.0)
        self.declare_parameter('visualize', True)
        self.declare_parameter('focal_length_px', 500.0)  # Camera focal length in pixels (needs calibration)
        self.declare_parameter('camera_width_px', 640)  # Camera image width
        self.declare_parameter('camera_height_px', 480)  # Camera image height
        self.declare_parameter('min_contour_area', 100)  # Minimum area to consider as bump
        self.declare_parameter('bump_match_distance_px', 50.0)  # Max pixel distance to match bumps across frames
        self.declare_parameter('bump_match_area_ratio', 0.7)  # Min area ratio to match bumps (0-1)
        
        self.camera_height = self.get_parameter('camera_height_cm').value
        self.detection_zone_distance = self.get_parameter('detection_zone_distance_cm').value
        self.visualize = self.get_parameter('visualize').value
        self.focal_length = self.get_parameter('focal_length_px').value
        self.img_width = self.get_parameter('camera_width_px').value
        self.img_height = self.get_parameter('camera_height_px').value
        self.min_contour_area = self.get_parameter('min_contour_area').value
        self.bump_match_distance = self.get_parameter('bump_match_distance_px').value
        self.bump_match_area_ratio = self.get_parameter('bump_match_area_ratio').value
        
        # Calculate camera tilt angle from geometry
        # Camera at height H, looking at point D cm ahead on ground
        # tilt_angle = arctan(H / D)
        self.camera_tilt_angle = np.arctan(self.camera_height / self.detection_zone_distance)
        
        # For speed calculation and bump tracking
        self.previous_bumps = []  # List of bumps from previous frame with tracking info
        self.previous_timestamp = None
        self.speed_cm_per_sec = 0.0
        self.num_speed_samples = 0  # For averaging speed across multiple bumps
        
        # Subscribe to contour image
        self.subscription = self.create_subscription(
            Image,
            'contour/image',
            self.contour_callback,
            10)
        
        # Publisher for bump data
        self.bump_publisher = self.create_publisher(Float32MultiArray, 'bumps/data', 10)
        
        # For visualization
        self.image_publisher = self.create_publisher(Image, 'bumps/visualization', 10)
        
        self.bridge = CvBridge()
        
        if self.visualize:
            cv2.namedWindow('Bump Detection', cv2.WINDOW_NORMAL)
        
        self.get_logger().info(
            f'Distance Node (Bump Detection) initialized:\n'
            f'  Camera Height: {self.camera_height:.1f} cm (above ground)\n'
            f'  Detection Zone Distance: {self.detection_zone_distance:.1f} cm (ahead of camera)\n'
            f'  Camera Tilt Angle: {np.degrees(self.camera_tilt_angle):.1f}°\n'
            f'  Focal Length: {self.focal_length:.1f} pixels\n'
            f'  Image Size: {self.img_width}x{self.img_height} pixels\n'
            f'  Min Contour Area: {self.min_contour_area} pixels²\n'
            f'  Bump Matching: {self.bump_match_distance}px distance, {self.bump_match_area_ratio:.1%} area ratio'
        )

    def contour_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Failed to convert image: {e}')
            return

        # Extract timestamp from message
        current_timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        
        # Process for bump detection
        bump_data = self.detect_bumps(cv_image)
        
        # Track bumps and calculate speed
        if self.previous_timestamp is not None:
            self.match_and_track_bumps(bump_data, current_timestamp)
        
        self.previous_timestamp = current_timestamp
        self.previous_bumps = bump_data
        
        # Publish bump data
        if bump_data:
            self.publish_bump_data(bump_data)
        
        # Visualize if enabled
        if self.visualize:
            viz_image = self.visualize_bumps(cv_image, bump_data)
            cv2.imshow('Bump Detection', viz_image)
            cv2.waitKey(1)
            
            # Also publish visualization
            try:
                viz_msg = self.bridge.cv2_to_imgmsg(viz_image, encoding='bgr8')
                self.image_publisher.publish(viz_msg)
            except Exception as e:
                self.get_logger().error(f'Failed to publish visualization: {e}')

    def detect_bumps(self, cv_image):
        """
        Detect bumps from contours in the image.
        Returns list of bump dictionaries with properties.
        """
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # Apply morphological operations to enhance bump detection
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bumps = []
        image_height, image_width = cv_image.shape[:2]
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter small contours
            if area < self.min_contour_area:
                continue
            
            # Get contour bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate contour properties
            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                continue
            
            # Centroid
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
            
            # Approximation for bump
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Calculate bump properties using corrected geometry
            distance_from_camera, forward_distance, lateral_distance = self.calculate_distance(cx, cy, image_width, image_height)
            height_cm = self.calculate_height(cy, image_height)
            depth_cm = self.calculate_depth(w, distance_from_camera)
            
            bump_data = {
                'contour': contour,
                'x': x,
                'y': y,
                'width': w,
                'height': h,
                'area': area,
                'centroid': (cx, cy),
                'distance_from_camera_cm': distance_from_camera,
                'forward_distance_cm': forward_distance,
                'lateral_distance_cm': lateral_distance,
                'height_cm': height_cm,
                'depth_cm': depth_cm,
                'approx': approx
            }
            
            bumps.append(bump_data)
        
        return bumps

    def match_and_track_bumps(self, current_bumps, current_timestamp):
        """
        Match bumps from current frame with previous frame and calculate speed.
        Updates bump data with matched pairs and calculates vehicle speed.
        """
        if not self.previous_bumps or not current_bumps:
            return
        
        time_delta = current_timestamp - self.previous_timestamp
        if time_delta <= 0:
            return
        
        speed_samples = []
        
        # For each current bump, try to find matching bump in previous frame
        for curr_bump in current_bumps:
            match_info = self.find_best_match(curr_bump, self.previous_bumps)
            
            if match_info is not None:
                prev_bump, match_quality = match_info
                
                # Calculate displacement in forward direction
                # Forward position is encoded in pixel_y (vertical position in image)
                # Lower pixel_y = farther forward
                pixel_y_displacement = prev_bump['y'] - curr_bump['y']
                
                # Convert pixel displacement to actual distance displacement
                # Use the average distance for better accuracy
                avg_forward_dist = (prev_bump.get('forward_distance_cm', self.detection_zone_distance) + 
                                   curr_bump.get('forward_distance_cm', self.detection_zone_distance)) / 2
                
                # Displacement in pixels maps to displacement in real distance via perspective
                # For forward motion: Δdist = Δpixel_y * avg_distance / focal_length
                distance_displacement_cm = (pixel_y_displacement * avg_forward_dist) / self.focal_length
                
                # Speed = distance / time
                if abs(distance_displacement_cm) > 0.5:  # Filter out noise
                    speed_sample = abs(distance_displacement_cm) / time_delta
                    speed_samples.append(speed_sample)
                    
                    # Add tracking info to current bump
                    curr_bump['matched'] = True
                    curr_bump['match_quality'] = match_quality
                    curr_bump['speed_sample_cm_per_sec'] = speed_sample
                else:
                    curr_bump['matched'] = False
            else:
                curr_bump['matched'] = False
        
        # Update average speed from all matched bumps
        if speed_samples:
            self.speed_cm_per_sec = np.mean(speed_samples)
            self.num_speed_samples = len(speed_samples)
        else:
            # Decay speed estimate slightly if no matches
            self.speed_cm_per_sec *= 0.9

    def find_best_match(self, current_bump, previous_bumps):
        """
        Find the best matching bump from previous frame based on:
        - Spatial proximity (centroid distance)
        - Area similarity
        - Height similarity
        
        Returns: (matched_bump, match_quality) or None if no good match found
        """
        best_match = None
        best_score = 0.0
        
        cx_curr, cy_curr = current_bump['centroid']
        area_curr = current_bump['area']
        height_curr = current_bump['height_cm']
        
        for prev_bump in previous_bumps:
            cx_prev, cy_prev = prev_bump['centroid']
            area_prev = prev_bump['area']
            height_prev = prev_bump['height_cm']
            
            # Distance between centroids
            centroid_distance = np.sqrt((cx_curr - cx_prev)**2 + (cy_curr - cy_prev)**2)
            
            # Only consider bumps within matching distance
            if centroid_distance > self.bump_match_distance:
                continue
            
            # Area ratio (0 to 1, where 1 is perfect match)
            area_ratio = min(area_curr, area_prev) / max(area_curr, area_prev)
            
            # Height similarity (penalize if very different)
            height_diff = abs(height_curr - height_prev)
            height_similarity = np.exp(-height_diff / 5.0)  # Gaussian, decay with height diff
            
            # Combined match score
            # Lower centroid distance = higher score
            distance_score = np.exp(-centroid_distance / self.bump_match_distance)
            match_score = (distance_score * 0.5 + 
                          area_ratio * 0.3 + 
                          height_similarity * 0.2)
            
            # Only match if both area ratio and distance are acceptable
            if area_ratio >= self.bump_match_area_ratio and match_score > best_score:
                best_score = match_score
                best_match = prev_bump
        
        if best_match is not None and best_score > 0.5:
            return (best_match, best_score)
        return None

    def calculate_distance(self, pixel_x, pixel_y, image_width, image_height):
        """
        Calculate 3D distance from camera to a point on the ground.
        
        Camera setup:
        - Height: 50cm above ground
        - Tilt: inclined to look at a point 50cm ahead on ground
        - Detection zone center: (50cm ahead, 0cm height)
        
        Returns: distance in cm from camera to the bump
        """
        # Normalize pixel coordinates to camera frame
        # Center pixel maps to detection zone center
        norm_x = (pixel_x - image_width / 2) / self.focal_length
        norm_y = (pixel_y - image_height / 2) / self.focal_length
        
        # Ray in camera coordinate system (x=horizontal, y=vertical after tilt)
        # We need to rotate the ray by the tilt angle
        # Camera tilt angle: angle looking down from horizontal
        
        # In camera frame: 
        # - norm_x gives horizontal angle (left-right)
        # - norm_y gives vertical angle in camera image (up-down in image)
        
        # Horizontal distance along the ground (forward direction):
        # At detection zone (norm_y=0): distance = 50cm
        # For other y positions: adjust based on vertical angle
        
        vertical_angle = np.arctan(norm_y)  # Angle in image plane
        adjusted_distance = self.detection_zone_distance / np.cos(vertical_angle) if np.cos(vertical_angle) > 0.01 else self.detection_zone_distance
        
        # Apply camera tilt to get actual distance
        # The vertical component from pixel affects how far the point is
        actual_forward_distance = adjusted_distance * np.cos(self.camera_tilt_angle + vertical_angle)
        
        # Lateral distance (left-right from centerline)
        horizontal_angle = np.arctan(norm_x)
        lateral_distance = actual_forward_distance * np.tan(horizontal_angle)
        
        # Total distance from camera
        distance_cm = np.sqrt(actual_forward_distance**2 + lateral_distance**2)
        
        return distance_cm, actual_forward_distance, lateral_distance

    def calculate_height(self, pixel_y, image_height):
        """
        Calculate actual height of bump above ground.
        
        The pixel_y position encodes the height via the camera's perspective.
        Camera tilt angle and focal length determine the mapping.
        """
        # Normalize vertical pixel position
        norm_y = (pixel_y - image_height / 2) / self.focal_length
        
        # Vertical angle from camera level
        vertical_angle = np.arctan(norm_y)
        
        # Height relative to camera level
        height_relative_to_camera = self.detection_zone_distance * np.tan(vertical_angle - self.camera_tilt_angle)
        
        # Height above ground
        height_above_ground = self.camera_height + height_relative_to_camera
        
        # Clamp to reasonable values
        height_above_ground = np.clip(height_above_ground, -5, self.camera_height + 30)
        
        return height_above_ground

    def calculate_depth(self, width_pixels, distance_cm):
        """
        Calculate bump depth/width (perpendicular to line of sight).
        Uses perspective projection based on focal length and distance.
        """
        # Convert pixel width to cm
        # width_cm = width_pixels * distance / focal_length
        width_cm = (width_pixels * distance_cm) / self.focal_length
        
        return width_cm

    def publish_bump_data(self, bumps):
        """
        Publish bump data as Float32MultiArray.
        Format: [num_bumps, vehicle_speed_cm_per_sec,
                 bump1_distance_cm, bump1_forward_dist_cm, bump1_height_cm, bump1_depth_cm, bump1_matched,
                 bump2_distance_cm, bump2_forward_dist_cm, bump2_height_cm, bump2_depth_cm, bump2_matched, ...]
        """
        data = [float(len(bumps)), self.speed_cm_per_sec]
        
        for bump in bumps:
            matched = 1.0 if bump.get('matched', False) else 0.0
            data.extend([
                bump['distance_from_camera_cm'],
                bump['forward_distance_cm'],
                bump['height_cm'],
                bump['depth_cm'],
                matched
            ])
        
        msg = Float32MultiArray()
        msg.data = data
        self.bump_publisher.publish(msg)
        
        # Log bump information
        if bumps:
            self.get_logger().info(
                f'Detected {len(bumps)} bump(s) | '
                f'Vehicle Speed: {self.speed_cm_per_sec:.2f} cm/s '
                f'({self.speed_cm_per_sec * 0.036:.2f} km/h) '
                f'[{self.num_speed_samples} samples]:'
            )
            for i, bump in enumerate(bumps):
                match_status = "✓ Tracked" if bump.get('matched', False) else "✗ New"
                speed_info = f" @ {bump.get('speed_sample_cm_per_sec', 0):.2f} cm/s" if bump.get('matched', False) else ""
                self.get_logger().info(
                    f"  Bump {i+1} ({match_status}): "
                    f"Dist={bump['distance_from_camera_cm']:.1f}cm, "
                    f"Forward={bump['forward_distance_cm']:.1f}cm, "
                    f"Height={bump['height_cm']:.1f}cm, "
                    f"Depth={bump['depth_cm']:.1f}cm{speed_info}"
                )

    def visualize_bumps(self, cv_image, bumps):
        """
        Draw bump information and measurements on image for visualization.
        Color coding:
        - Green box: Tracked bump (matched from previous frame)
        - Blue box: New bump (not matched)
        """
        viz_image = cv_image.copy()
        h, w = viz_image.shape[:2]
        
        for bump in bumps:
            # Determine color based on tracking status
            is_tracked = bump.get('matched', False)
            box_color = (0, 255, 0) if is_tracked else (255, 0, 0)  # Green for tracked, Blue for new
            text_color = (0, 255, 0) if is_tracked else (0, 165, 255)  # Green for tracked, Orange for new
            
            # Draw bounding box
            x, y, bw, bh = bump['x'], bump['y'], bump['width'], bump['height']
            cv2.rectangle(viz_image, (x, y), (x + bw, y + bh), box_color, 2)
            
            # Draw contour (darker version of box color)
            contour_color = tuple(int(c * 0.7) for c in box_color)
            cv2.drawContours(viz_image, [bump['contour']], 0, contour_color, 1)
            
            # Draw centroid (red)
            cx, cy = bump['centroid']
            cv2.circle(viz_image, (cx, cy), 5, (0, 0, 255), -1)
            
            # Put text with measurements
            if is_tracked:
                speed_text = f" {bump.get('speed_sample_cm_per_sec', 0):.1f}cm/s" if 'speed_sample_cm_per_sec' in bump else ""
                text = (
                    f"D:{bump['distance_from_camera_cm']:.0f}cm "
                    f"H:{bump['height_cm']:.0f}cm "
                    f"W:{bump['depth_cm']:.0f}cm{speed_text}"
                )
            else:
                text = (
                    f"D:{bump['distance_from_camera_cm']:.0f}cm "
                    f"H:{bump['height_cm']:.0f}cm "
                    f"W:{bump['depth_cm']:.0f}cm [NEW]"
                )
            
            cv2.putText(
                viz_image, text, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1
            )
            
            # Draw vertical line through centroid to show horizontal position
            cv2.line(viz_image, (cx, 0), (cx, h), (100, 100, 100), 1)
        
        # Draw camera reference line (center) - thick white line
        cv2.line(viz_image, (w // 2, 0), (w // 2, h), (255, 255, 255), 3)
        cv2.putText(
            viz_image, "Camera Center",
            (w // 2 + 5, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
        
        # Add camera parameters and speed info at bottom
        speed_kmh = self.speed_cm_per_sec * 0.036
        info_text = (
            f"Speed: {self.speed_cm_per_sec:.1f}cm/s ({speed_kmh:.2f}km/h) | "
            f"Camera: {self.camera_height:.0f}cm @ {np.degrees(self.camera_tilt_angle):.0f}° | "
            f"Bumps: {len(bumps)} (Tracked: {sum(1 for b in bumps if b.get('matched', False))})"
        )
        cv2.putText(
            viz_image, info_text, (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 200, 100), 1
        )
        
        return viz_image


def main(args=None) -> None:
    """Initialize and run the distance/bump detection node."""
    rclpy.init(args=args)
    distance_node = DistanceNode()
    rclpy.spin(distance_node)
    distance_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
