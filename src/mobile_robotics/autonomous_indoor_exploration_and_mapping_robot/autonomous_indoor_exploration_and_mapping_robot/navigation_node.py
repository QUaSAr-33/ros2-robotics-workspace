import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import json
import time
import cv2
import numpy as np

# --- Finite State Machine Definitions ---
class BehaviorState:
    IDLE = "IDLE"
    EXPLORE = "EXPLORE"
    AVOID = "AVOID"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STOPPED = "STOPPED"

class NavigationNode(Node):
    def __init__(self):
        super().__init__('navigation_node')

        # --- Parameters ---
        self.declare_parameter('decision_cooldown_sec', 0.75) # Hysteresis to prevent twitching
        self.declare_parameter('trust_threshold', 20.0)       # Minimum persistence score to react
        self.declare_parameter('exploration_speed', 0.4)
        self.declare_parameter('turn_speed', 0.3)
        self.declare_parameter('enable_debug_viz', True)

        self.cooldown = self.get_parameter('decision_cooldown_sec').value
        self.trust_thresh = self.get_parameter('trust_threshold').value
        self.explore_speed = self.get_parameter('exploration_speed').value
        self.turn_speed = self.get_parameter('turn_speed').value
        self.enable_viz = self.get_parameter('enable_debug_viz').value

        # --- Internal Navigation State ---
        self.current_behavior = BehaviorState.IDLE
        self.last_decision_time = time.time()
        self.latest_scene_analysis = {}
        self.latest_image = None # Stored for debug rendering
        self.bridge = CvBridge()

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        # --- Subscriptions ---
        self.sub_semantic = self.create_subscription(String, '/semantic/summary', self.semantic_callback, 10)
        self.sub_image = self.create_subscription(Image, '/camera/image_raw', self.image_callback, qos)

        # --- Publishers ---
        self.pub_cmd = self.create_publisher(String, '/navigation/cmd', 10)
        
        if self.enable_viz:
            self.pub_viz = self.create_publisher(Image, '/navigation/debug', qos)

        self.get_logger().info("Semantic-Reactive Navigation Node Started")

    def image_callback(self, msg):
        """Asynchronously stores the latest image purely for drawing the debug HUD."""
        self.latest_image = msg

    def semantic_callback(self, msg):
        """Main Navigation Pipeline Triggered by Semantic Memory Updates"""
        memory = self.parse_semantic_summary(msg.data)
        if memory is None:
            return

        scene = self.analyze_scene(memory)
        behavior, reason = self.select_behavior(scene)
        cmd_dict = self.generate_command(behavior, reason)
        
        self.publish_command(cmd_dict)

        if self.enable_viz and self.latest_image is not None and self.pub_viz.get_subscription_count() > 0:
            self.publish_debug(scene, behavior, cmd_dict)

    # ==========================================
    # MODULAR NAVIGATION PIPELINE
    # ==========================================

    def parse_semantic_summary(self, json_str):
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            self.get_logger().error(f"Failed to parse semantic memory: {e}")
            return None

    def analyze_scene(self, memory):
        """Filters untrusted data and extracts actionable scene context."""
        objects = memory.get('objects', {})
        
        scene = {
            'center_blocked': False,
            'left_weight': 0,
            'right_weight': 0,
            'threat_approaching': False,
            'trusted_objects': 0
        }

        for tid, obj in objects.items():
            # 1. Persistence-Based Trust Filter
            if obj['persistence_score'] < self.trust_thresh:
                continue # Ignore transient ghosts/flashes

            scene['trusted_objects'] += 1

            # 2. Dynamic Threat Detection
            if obj['region'] == 'center' and obj['approach_state'] == 'approaching':
                scene['threat_approaching'] = True

            # 3. Region Density Mapping (Using BBox area as a proxy for physical blockage)
            weight = obj['bbox_area'] 
            
            if obj['region'] == 'center':
                scene['center_blocked'] = True
            elif obj['region'] == 'left':
                scene['left_weight'] += weight
            elif obj['region'] == 'right':
                scene['right_weight'] += weight

        self.latest_scene_analysis = scene
        return scene

    def select_behavior(self, scene):
        """Finite State Machine with Hysteresis (Cooldown) and Safety Overrides."""
        current_time = time.time()
        elapsed = current_time - self.last_decision_time

        # EMERGENCY OVERRIDE: Bypass cooldown if an object is actively moving towards us
        if scene['threat_approaching']:
            self.current_behavior = BehaviorState.AVOID
            self.last_decision_time = current_time
            return self.current_behavior, "threat_approaching_center"

        # HYSTERESIS: Prevent oscillation by holding the current decision for X seconds
        if elapsed < self.cooldown and self.current_behavior != BehaviorState.IDLE:
            # Return current behavior without resetting the timer
            return self.current_behavior, "cooldown_active"

        # --- FSM Logic ---
        new_behavior = BehaviorState.IDLE
        reason = "unknown"

        if scene['center_blocked']:
            # Region Preference Logic
            if scene['left_weight'] < scene['right_weight']:
                new_behavior = BehaviorState.TURN_LEFT
                reason = "center_blocked_left_clearer"
            else:
                new_behavior = BehaviorState.TURN_RIGHT
                reason = "center_blocked_right_clearer"
        else:
            new_behavior = BehaviorState.EXPLORE
            reason = "center_clear"

        # Lock in new decision
        self.current_behavior = new_behavior
        self.last_decision_time = current_time
        return new_behavior, reason

    def generate_command(self, behavior, reason):
        """Translates FSM state into an abstract motion intent."""
        cmd = {
            "action": "stop",
            "speed": 0.0,
            "reason": reason
        }

        if behavior == BehaviorState.EXPLORE:
            cmd["action"] = "move_forward"
            cmd["speed"] = self.explore_speed
        elif behavior == BehaviorState.TURN_LEFT:
            cmd["action"] = "turn_left"
            cmd["speed"] = self.turn_speed
        elif behavior == BehaviorState.TURN_RIGHT:
            cmd["action"] = "turn_right"
            cmd["speed"] = self.turn_speed
        elif behavior == BehaviorState.AVOID:
            cmd["action"] = "stop"  # In V2, this could be "move_backward"
            cmd["speed"] = 0.0
            
        return cmd

    def publish_command(self, cmd_dict):
        msg = String()
        msg.data = json.dumps(cmd_dict)
        self.pub_cmd.publish(msg)

    def publish_debug(self, scene, behavior, cmd):
        """Draws a Heads-Up Display (HUD) indicating what the robot is 'thinking'."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(self.latest_image, desired_encoding='bgr8')
        except CvBridgeError:
            return

        h, w = cv_image.shape[:2]
        
        # Darken the top area for readable text
        overlay = cv_image.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv_image = cv2.addWeighted(overlay, 0.6, cv_image, 0.4, 0)

        # Render FSM State & Intent
        cv2.putText(cv_image, f"STATE: {behavior}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(cv_image, f"ACTION: {cmd['action']} @ {cmd['speed']}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(cv_image, f"REASON: {cmd['reason']}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Render Scene Analysis Metrics
        analysis_str = f"Trusted Objs: {scene['trusted_objects']} | L-Wt: {scene['left_weight']:.0f} | R-Wt: {scene['right_weight']:.0f}"
        cv2.putText(cv_image, analysis_str, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

        # Draw Warning borders if blocked/avoiding
        if scene['threat_approaching']:
            cv2.rectangle(cv_image, (0, 0), (w, h), (0, 0, 255), 6) # Red border
        elif scene['center_blocked']:
            cv2.rectangle(cv_image, (0, 0), (w, h), (0, 165, 255), 4) # Orange border

        try:
            out_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
            out_msg.header = self.latest_image.header
            self.pub_viz.publish(out_msg)
        except CvBridgeError:
            pass

def main(args=None):
    rclpy.init(args=args)
    try:
        node = NavigationNode()
        rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if 'node' in locals(): node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()