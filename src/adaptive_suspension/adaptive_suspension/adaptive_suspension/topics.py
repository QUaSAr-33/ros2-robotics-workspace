"""
adaptive_suspension/topics.py
Centralized topic names and shared data helpers.
All nodes import from here to avoid string typos.
"""

import json
import time

# ── Topic Names ──────────────────────────────────────────────────────────────

TOPIC_RAW_IMAGE         = '/suspension/camera/raw'
TOPIC_ANNOTATED_IMAGE   = '/suspension/camera/annotated'

TOPIC_ROAD_PROFILE      = '/suspension/road/profile'       # JSON string
TOPIC_BUMP_EVENTS       = '/suspension/road/bumps'         # JSON string
TOPIC_ROAD_ROUGHNESS    = '/suspension/road/roughness'     # Float32

TOPIC_VEHICLE_SPEED     = '/suspension/vehicle/speed_mps'  # Float32
TOPIC_VEHICLE_STATE     = '/suspension/vehicle/state'      # JSON string

TOPIC_PREDETECTION      = '/suspension/control/predetection'  # JSON string

TOPIC_PID_OUTPUT        = '/suspension/control/pid_output'    # Float32
TOPIC_DAMPING_CMD       = '/suspension/control/damping'       # Float32
TOPIC_PID_DEBUG         = '/suspension/control/pid_debug'     # JSON string

TOPIC_SERIAL_PACKET     = '/suspension/output/serial_packet'  # String (CSV/JSON)

TOPIC_SYSTEM_STATUS     = '/suspension/system/status'         # JSON string
TOPIC_DIAGNOSTICS       = '/suspension/system/diagnostics'    # JSON string


# ── Data Packet Helpers ───────────────────────────────────────────────────────

def make_bump_event(bump_id: int,
                    distance_m: float,
                    height_px: float,
                    width_px: float,
                    severity: int,
                    center_x_fraction: float,
                    timestamp: float = None) -> str:
    """Serialize a single bump event to JSON string."""
    return json.dumps({
        'id': bump_id,
        'distance_m': round(distance_m, 4),
        'height_px': round(height_px, 2),
        'width_px': round(width_px, 2),
        'severity': severity,          # 0=smooth 1=minor 2=moderate 3=severe
        'cx_frac': round(center_x_fraction, 4),
        'ts': timestamp or time.time(),
    })


def make_road_profile(profile_array: list,
                      roi_rect: tuple,
                      bump_list: list,
                      roughness: float,
                      timestamp: float = None) -> str:
    """Serialize full road profile to JSON string."""
    return json.dumps({
        'profile': [round(v, 3) for v in profile_array],
        'roi': roi_rect,               # (x, y, w, h) in pixels
        'bumps': bump_list,
        'roughness': round(roughness, 4),
        'ts': timestamp or time.time(),
    })


def make_vehicle_state(speed_mps: float,
                       accel_mps2: float = 0.0,
                       timestamp: float = None) -> str:
    return json.dumps({
        'speed_mps': round(speed_mps, 4),
        'accel_mps2': round(accel_mps2, 4),
        'ts': timestamp or time.time(),
    })


def make_predetection_event(bump_list: list,
                             arrival_time: float,
                             speed_mps: float,
                             timestamp: float = None) -> str:
    return json.dumps({
        'bumps': bump_list,
        'arrival_time': round(arrival_time, 4),
        'speed_mps': round(speed_mps, 4),
        'ts': timestamp or time.time(),
    })


def make_pid_debug(p: float, i: float, d: float,
                   error: float, output: float,
                   setpoint: float, timestamp: float = None) -> str:
    return json.dumps({
        'p': round(p, 4),
        'i': round(i, 4),
        'd': round(d, 4),
        'error': round(error, 4),
        'output': round(output, 4),
        'setpoint': round(setpoint, 4),
        'ts': timestamp or time.time(),
    })


def make_system_status(node_statuses: dict, timestamp: float = None) -> str:
    return json.dumps({
        'nodes': node_statuses,
        'ts': timestamp or time.time(),
    })


# ── Severity helpers ──────────────────────────────────────────────────────────

def classify_bump_severity(height_px: float,
                            width_px: float,
                            pixels_per_meter: float = 200.0) -> int:
    """
    Returns:
        0 = smooth / no bump
        1 = minor  (< 2 cm equivalent)
        2 = moderate (2–5 cm)
        3 = severe  (> 5 cm)
    """
    height_m = height_px / pixels_per_meter
    if height_m < 0.005:
        return 0
    elif height_m < 0.02:
        return 1
    elif height_m < 0.05:
        return 2
    else:
        return 3


SEVERITY_LABELS = {0: 'SMOOTH', 1: 'MINOR', 2: 'MODERATE', 3: 'SEVERE'}
SEVERITY_COLORS_BGR = {
    0: (50, 200, 50),    # green
    1: (0, 200, 255),    # yellow
    2: (0, 130, 255),    # orange
    3: (0, 50, 240),     # red
}
