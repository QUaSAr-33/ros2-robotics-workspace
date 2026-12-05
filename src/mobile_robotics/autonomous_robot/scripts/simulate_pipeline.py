#!/usr/bin/env python3
"""
scripts/simulate_pipeline.py
=============================
Run the FULL vision pipeline in simulation mode — no ROS2, no hardware.
Uses OpenCV directly to chain: Camera → Preprocess → Detect → Track → Map

Purpose:
  - Validate the whole pipeline works on your laptop
  - Debug detection / tracking visually before installing ROS2
  - Benchmark FPS at each stage

Usage:
  python3 scripts/simulate_pipeline.py
  python3 scripts/simulate_pipeline.py --source /path/to/video.mp4
  python3 scripts/simulate_pipeline.py --source 0     # webcam 0
  python3 scripts/simulate_pipeline.py --source 1 --model yolov8s.pt
  python3 scripts/simulate_pipeline.py --no-detection  # CV only, faster

Controls (while running):
  Q / ESC  : quit
  P        : pause / resume
  S        : save current frame to /tmp/robot_capture.jpg
  F        : toggle fullscreen
  +/-      : increase/decrease detection confidence
  M        : cycle display mode (all panels / detection only / map only)
"""

import cv2
import numpy as np
import argparse
import math
import time
from dataclasses import dataclass, field
from typing import Optional
from collections import deque


# ── Args ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Autonomous Robot — simulation pipeline")
    p.add_argument("--source",       default="0",        help="Camera index, video path, or RTSP URL")
    p.add_argument("--model",        default="yolov8n.pt",help="YOLOv8 model weights")
    p.add_argument("--conf",         type=float, default=0.45, help="Detection confidence")
    p.add_argument("--width",        type=int,   default=640)
    p.add_argument("--height",       type=int,   default=480)
    p.add_argument("--no-detection", action="store_true", help="Skip YOLO (classical CV only)")
    p.add_argument("--save-video",   default="",         help="Save output to this .mp4 path")
    return p.parse_args()


# ── Colour helpers ────────────────────────────────────────────────────────────
PALETTE = [
    (255, 80,  80),  (80, 255,  80),  (80,  80, 255),
    (255, 255,  80), (80, 255, 255),  (255, 80, 255),
    (255, 160,  80), (80, 255, 160),  (160, 80, 255),
]

def class_color(cid: int):
    return PALETTE[cid % len(PALETTE)]


# ── Simple SORT tracker (self-contained) ─────────────────────────────────────
@dataclass
class SimpleTrack:
    id:         int
    cx:         float
    cy:         float
    class_name: str
    conf:       float
    age:        int = 0
    hits:       int = 1
    trail:      deque = field(default_factory=lambda: deque(maxlen=30))

    def update(self, cx, cy, conf):
        self.cx, self.cy, self.conf = cx, cy, conf
        self.hits += 1
        self.trail.append((int(cx), int(cy)))

    def predict(self):
        self.age += 1

_next_id = 1
_tracks: list[SimpleTrack] = []

def simple_track(detections: list) -> list:
    """detections: [(cx,cy,w,h,class_id,class_name,conf), ...]"""
    global _next_id, _tracks

    for t in _tracks:
        t.predict()

    matched = set()
    for det in detections:
        cx, cy, w, h, cid, cname, conf = det
        best_t, best_d = None, 120.0
        for t in _tracks:
            if t.class_name != cname:
                continue
            d = math.hypot(t.cx - cx, t.cy - cy)
            if d < best_d:
                best_d, best_t = d, t
        if best_t:
            best_t.update(cx, cy, conf)
            best_t.trail.append((int(cx), int(cy)))
            matched.add(id(best_t))
        else:
            t = SimpleTrack(_next_id, cx, cy, cname, conf)
            t.trail.append((int(cx), int(cy)))
            _tracks.append(t)
            _next_id += 1

    _tracks = [t for t in _tracks if t.age < 15]
    return _tracks


# ── SemanticMap (simplified for sim) ─────────────────────────────────────────
class SimSemanticMap:
    def __init__(self, size=600, scale=40):
        self.size   = size
        self.scale  = scale         # pixels per metre
        self.objects: dict = {}     # id → {label, x, y, count}
        self._nid   = 1
        self._oid_to_color: dict = {}

    def add(self, label: str, world_x: float, world_y: float, conf: float):
        merge_d = 1.0   # m
        for oid, obj in self.objects.items():
            if obj["label"] == label and math.hypot(obj["x"] - world_x, obj["y"] - world_y) < merge_d:
                obj["x"] = 0.3 * world_x + 0.7 * obj["x"]
                obj["y"] = 0.3 * world_y + 0.7 * obj["y"]
                obj["count"] += 1
                return
        self.objects[self._nid] = {"label": label, "x": world_x, "y": world_y, "count": 1, "conf": conf}
        self._nid += 1

    def render(self, robot_x=0.0, robot_y=0.0) -> np.ndarray:
        s  = self.size
        sc = self.scale
        img = np.zeros((s, s, 3), dtype=np.uint8)
        # Grid
        for i in range(0, s, sc * 2):
            cv2.line(img, (i, 0), (i, s), (30, 30, 30), 1)
            cv2.line(img, (0, i), (s, i), (30, 30, 30), 1)

        cx, cy = s // 2, s // 2

        for oid, obj in self.objects.items():
            if obj["count"] < 2:
                continue
            color = self._oid_to_color.setdefault(oid, PALETTE[oid % len(PALETTE)])
            px = int(cx + obj["x"] * sc)
            py = int(cy - obj["y"] * sc)
            if 0 <= px < s and 0 <= py < s:
                r = min(4 + obj["count"], 16)
                cv2.circle(img, (px, py), r, color, -1)
                cv2.putText(img, f"{obj['label']}", (px + 8, py + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        # Robot
        rpx = int(cx + robot_x * sc)
        rpy = int(cy - robot_y * sc)
        cv2.circle(img, (rpx, rpy), 9, (0, 255, 128), -1)
        cv2.circle(img, (rpx, rpy), 9, (255, 255, 255), 1)

        cv2.putText(img, "SEMANTIC MAP", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.putText(img, f"{len([o for o in self.objects.values() if o['count']>=2])} objects",
                    (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
        return img


# ── FPS tracker ───────────────────────────────────────────────────────────────
class FPS:
    def __init__(self, window=30):
        self._times = deque(maxlen=window)

    def tick(self):
        self._times.append(time.time())

    @property
    def fps(self):
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0] + 1e-6)


# ── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Open video source ────────────────────────────────────────────
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {args.source}")
        return

    # ── Load YOLO ────────────────────────────────────────────────────
    model = None
    if not args.no_detection:
        try:
            from ultralytics import YOLO
            print(f"[INFO] Loading YOLO model: {args.model}")
            model = YOLO(args.model)
            print("[INFO] YOLO ready")
        except ImportError:
            print("[WARN] ultralytics not installed — running CV-only mode")

    # ── Background subtractor ─────────────────────────────────────────
    bg_sub = cv2.createBackgroundSubtractorMOG2(history=300, detectShadows=False)

    # ── Video writer ─────────────────────────────────────────────────
    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, 20,
                                 (args.width * 2, args.height + 180))

    # ── State ────────────────────────────────────────────────────────
    sem_map = SimSemanticMap()
    fps_cam = FPS(); fps_det = FPS()
    conf_thr  = args.conf
    paused    = False
    display   = 0   # 0=all, 1=det only, 2=map only
    prev_gray = None

    # Simulated robot position (drifts slowly for demo)
    robot_x, robot_y, robot_yaw = 0.0, 0.0, 0.0
    frame_count = 0

    print("\n[PIPELINE] Running. Controls: Q=quit P=pause S=save +/-=conf M=mode\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if isinstance(src, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                break
            fps_cam.tick()
            frame_count += 1

        gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred  = cv2.GaussianBlur(gray, (5, 5), 0)

        # ── Stage 1: Background subtraction ──────────────────────────
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        preprocessed = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        motion_mask  = bg_sub.apply(blurred, learningRate=0.005)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        motion_mask  = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)

        # ── Stage 2: Optical flow ────────────────────────────────────
        flow_viz = np.zeros_like(frame)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            hsv = np.zeros_like(frame)
            hsv[..., 0] = ang * 180 / np.pi / 2
            hsv[..., 1] = 255
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            flow_viz = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        prev_gray = gray.copy()

        # ── Stage 3: YOLO detection ───────────────────────────────────
        det_frame   = frame.copy()
        detections  = []

        if model and not paused:
            try:
                results = model.predict(frame, conf=conf_thr, verbose=False, max_det=30)
                fps_det.tick()
                if results and len(results[0].boxes) > 0:
                    names = results[0].names
                    for box in results[0].boxes:
                        cid  = int(box.cls[0])
                        conf = float(box.conf[0])
                        name = names[cid]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        bw, bh = x2-x1, y2-y1
                        cx, cy = (x1+x2)//2, (y1+y2)//2

                        # Rough depth estimate
                        REAL_H = {0:1.7, 56:0.9, 57:0.85, 59:0.6, 60:0.75}
                        rh = REAL_H.get(cid, 0.5)
                        depth = rh * (args.height * 1.2) / bh if bh > 0 else -1

                        color = class_color(cid)
                        cv2.rectangle(det_frame, (x1,y1), (x2,y2), color, 2)
                        label = f"{name} {conf:.2f}"
                        if depth > 0: label += f" {depth:.1f}m"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(det_frame, (x1, y1-th-8), (x1+tw+4, y1), color, -1)
                        cv2.putText(det_frame, label, (x1+2, y1-4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

                        detections.append((cx, cy, bw, bh, cid, name, conf))

                        # Project to world (simplified: robot at 0,0 looking forward)
                        if depth > 0:
                            bearing = math.atan2(cx - args.width/2, args.width/1.2)
                            wx = robot_x + depth * math.cos(robot_yaw + bearing)
                            wy = robot_y + depth * math.sin(robot_yaw + bearing)
                            sem_map.add(name, wx, wy, conf)
            except Exception as e:
                cv2.putText(det_frame, f"Detection error: {e}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        # ── Stage 4: Tracking ─────────────────────────────────────────
        tracks = simple_track(detections)
        for t in tracks:
            if t.hits >= 2:
                pts = list(t.trail)
                for i in range(1, len(pts)):
                    cv2.line(det_frame, pts[i-1], pts[i], class_color(hash(t.class_name) % 9), 2)
                cv2.putText(det_frame, f"#{t.id}", (int(t.cx), int(t.cy)-18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,220,255), 2, cv2.LINE_AA)

        # ── Simulate robot drift ──────────────────────────────────────
        robot_x += 0.002 * math.cos(frame_count * 0.02)
        robot_y += 0.002 * math.sin(frame_count * 0.03)

        # ── Build composite display ───────────────────────────────────
        H, W = frame.shape[:2]
        mask_3ch = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
        map_img  = sem_map.render(robot_x, robot_y)
        map_img  = cv2.resize(map_img, (W//2, H//2))

        if display == 0:
            # 2×2 grid: original | detected | motion+flow | map
            top = np.hstack([preprocessed, det_frame])
            fl_small = cv2.resize(flow_viz, (W//2, H//2))
            mk_small = cv2.resize(mask_3ch, (W//2, H//2))
            bot_left = np.hstack([mk_small, fl_small])
            bot = np.hstack([bot_left, cv2.resize(map_img, (W, H//2))])
            combined = np.vstack([top, bot])
        elif display == 1:
            combined = det_frame
        else:
            combined = cv2.resize(map_img, (W, H))

        # ── HUD overlay ───────────────────────────────────────────────
        hud_lines = [
            f"FPS cam:{fps_cam.fps:.0f}  det:{fps_det.fps:.0f}",
            f"Detections:{len(detections)}  Tracks:{len([t for t in tracks if t.hits>=2])}",
            f"Map objects:{len(sem_map.objects)}  conf:{conf_thr:.2f}",
            f"{'PAUSED' if paused else 'RUNNING'}  mode={['ALL','DET','MAP'][display]}",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(combined, line, (8, 22 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 120), 1, cv2.LINE_AA)

        cv2.imshow("Autonomous Robot — Simulation", combined)

        if writer:
            writer.write(cv2.resize(combined, (args.width * 2, args.height + 180)))

        # ── Key handling ──────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('s'):
            cv2.imwrite("/tmp/robot_capture.jpg", combined)
            print("[INFO] Saved /tmp/robot_capture.jpg")
        elif key == ord('m'):
            display = (display + 1) % 3
        elif key == ord('+'):
            conf_thr = min(0.95, conf_thr + 0.05)
        elif key == ord('-'):
            conf_thr = max(0.05, conf_thr - 0.05)

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Pipeline finished.")


if __name__ == "__main__":
    main()
