"""
Web Dashboard Application for Real-Time Hand Tracking, Finger Counting,
and Two-Hand Love Gesture Recognition.
Streams live video and real-time telemetry to any web browser.
"""

import os
import sys
import time
import math
import threading
from typing import Dict, Any, Optional
import cv2
import numpy as np
from flask import Flask, render_template_string, Response, jsonify, request

from hand_detector import HandDetector
from finger_counter import FingerCounter

app = Flask(__name__)

# Global Application State
class VideoStreamState:
    def __init__(self):
        self.lock = threading.Lock()
        self.cap: Optional[cv2.VideoCapture] = None
        self.detector = HandDetector(mode="video", max_hands=2, detection_con=0.6, track_con=0.6)
        self.counter = FingerCounter(smooth_history=4)
        self.flip_image = True
        self.draw_skeleton = True
        self.draw_box = True
        self.fps = 0.0
        self.prev_time = time.time()
        self.fps_buffer = []
        self.latest_stats = {
            "num_hands": 0,
            "total_fingers": 0,
            "left_count": 0,
            "right_count": 0,
            "has_left": False,
            "has_right": False,
            "hands_details": [],
            "love_detected": False,
            "gesture_status": "No Hands Detected",
            "love_confidence": 0.0,
            "fps": 0.0,
            "camera_connected": False,
        }
        self.running = True

    def init_camera(self):
        if self.cap is not None and self.cap.isOpened():
            return True
        for idx in [0, 1, 2]:
            if sys.platform.startswith("win"):
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    self.cap = cap
                    self.latest_stats["camera_connected"] = True
                    print(f"[Web App] Connected to webcam at index {idx}.")
                    return True
                cap.release()
        self.latest_stats["camera_connected"] = False
        return False

    def update_fps(self):
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            self.fps_buffer.append(1.0 / dt)
            if len(self.fps_buffer) > 12:
                self.fps_buffer.pop(0)
            self.fps = round(sum(self.fps_buffer) / len(self.fps_buffer), 1)

state = VideoStreamState()

HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Hand Tracker, Finger Counter &amp; Love Gesture Recognition</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-dark: #0a0e17;
            --card-bg: rgba(16, 23, 38, 0.78);
            --border-cyan: #00e5ff;
            --border-emerald: #00e676;
            --border-amber: #ffb300;
            --border-pink: #ff2a8d;
            --text-main: #f0f4f8;
            --text-dim: #94a3b8;
            --glow-cyan: 0 0 15px rgba(0, 229, 255, 0.45);
            --glow-emerald: 0 0 15px rgba(0, 230, 118, 0.45);
            --glow-pink: 0 0 20px rgba(255, 42, 141, 0.65);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            background: radial-gradient(circle at 50% 20%, #111a2e 0%, var(--bg-dark) 100%);
            color: var(--text-main);
            font-family: 'Rajdhani', sans-serif;
            min-height: 100vh;
            padding: 20px;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(0, 229, 255, 0.3);
            border-radius: 14px;
            padding: 16px 28px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        }

        .header-title h1 {
            font-family: 'Orbitron', monospace;
            font-size: 1.45rem;
            letter-spacing: 1.5px;
            background: linear-gradient(90deg, #00e5ff, #ff2a8d, #00e676);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .header-title p {
            color: var(--text-dim);
            font-size: 0.95rem;
            margin-top: 4px;
        }

        .status-badges {
            display: flex;
            gap: 12px;
            align-items: center;
        }

        .badge {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.15);
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 0.88rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .pulse-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #00e676;
            box-shadow: 0 0 10px #00e676;
            animation: pulse 1.5s infinite;
        }

        @keyframes pulse {
            0% { transform: scale(0.95); opacity: 0.7; }
            50% { transform: scale(1.2); opacity: 1; }
            100% { transform: scale(0.95); opacity: 0.7; }
        }

        /* Layout Grid */
        .main-grid {
            display: grid;
            grid-template-columns: 1fr 340px;
            gap: 20px;
        }

        @media (max-width: 1080px) {
            .main-grid {
                grid-template-columns: 1fr;
            }
        }

        /* Video Stage */
        .video-container {
            background: #000;
            border: 1px solid rgba(0, 229, 255, 0.35);
            border-radius: 14px;
            overflow: hidden;
            position: relative;
            box-shadow: var(--glow-cyan);
            aspect-ratio: 16 / 9;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .video-feed {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        .video-overlay-banner {
            position: absolute;
            top: 14px;
            left: 14px;
            background: rgba(10, 14, 23, 0.75);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(0, 229, 255, 0.4);
            padding: 6px 14px;
            border-radius: 8px;
            font-family: 'Orbitron', monospace;
            font-size: 0.82rem;
            color: #00e5ff;
        }

        /* Love Alert Banner (floating over video) */
        .love-alert {
            display: none;
            position: absolute;
            top: 18px;
            right: 18px;
            background: rgba(40, 10, 30, 0.88);
            backdrop-filter: blur(10px);
            border: 2px solid #ff2a8d;
            box-shadow: var(--glow-pink);
            color: #fff;
            padding: 10px 22px;
            border-radius: 12px;
            font-family: 'Orbitron', monospace;
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: 1.5px;
            animation: heartBeat 1.2s infinite ease-in-out;
            z-index: 10;
        }

        @keyframes heartBeat {
            0% { transform: scale(1); }
            14% { transform: scale(1.1); }
            28% { transform: scale(1); }
            42% { transform: scale(1.14); }
            70% { transform: scale(1); }
        }

        /* Control Bar beneath Video */
        .video-controls {
            display: flex;
            gap: 12px;
            margin-top: 14px;
        }

        .btn {
            background: rgba(16, 23, 38, 0.85);
            border: 1px solid rgba(0, 229, 255, 0.4);
            color: var(--text-main);
            padding: 10px 18px;
            border-radius: 8px;
            font-family: 'Rajdhani', sans-serif;
            font-size: 1rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s ease;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }

        .btn:hover {
            background: #00e5ff;
            color: #000;
            box-shadow: var(--glow-cyan);
        }

        .btn-reset {
            border-color: #00e676;
        }
        .btn-reset:hover {
            background: #00e676;
            color: #000;
            box-shadow: var(--glow-emerald);
        }

        /* Metrics Sidebar */
        .metrics-sidebar {
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .card {
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
            position: relative;
            overflow: hidden;
            transition: all 0.3s ease;
        }

        .card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: #7c4dff;
        }

        .card-total {
            border-color: rgba(0, 230, 118, 0.4);
        }
        .card-total::before {
            background: #00e676;
            box-shadow: var(--glow-emerald);
        }

        /* When Love Gesture Active */
        .card-love-active {
            border-color: #ff2a8d !important;
            box-shadow: var(--glow-pink) !important;
        }
        .card-love-active::before {
            background: #ff2a8d !important;
            box-shadow: var(--glow-pink) !important;
        }

        .card-left {
            border-color: rgba(255, 179, 0, 0.35);
        }
        .card-left::before {
            background: #ffb300;
        }

        .card-right {
            border-color: rgba(0, 229, 255, 0.35);
        }
        .card-right::before {
            background: #00e5ff;
        }

        .card-title {
            font-family: 'Orbitron', monospace;
            font-size: 0.88rem;
            letter-spacing: 1px;
            color: var(--text-dim);
            text-transform: uppercase;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .card-status {
            font-size: 0.75rem;
            padding: 3px 8px;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.08);
        }
        .status-active {
            background: rgba(0, 230, 118, 0.18);
            color: #00e676;
            border: 1px solid rgba(0, 230, 118, 0.4);
        }
        .status-love {
            background: rgba(255, 42, 141, 0.22);
            color: #ff2a8d;
            border: 1px solid #ff2a8d;
            font-weight: 700;
        }

        .card-value {
            font-family: 'Orbitron', monospace;
            font-size: 3.2rem;
            font-weight: 900;
            margin: 8px 0;
            line-height: 1;
            transition: all 0.2s ease;
        }

        .total-glow {
            color: #00e676;
            text-shadow: 0 0 20px rgba(0, 230, 118, 0.5);
        }
        .love-glow {
            color: #ff2a8d !important;
            text-shadow: 0 0 25px rgba(255, 42, 141, 0.8) !important;
            font-size: 2.6rem !important;
        }

        .left-glow {
            color: #ffb300;
        }

        .right-glow {
            color: #00e5ff;
        }

        /* Finger Pills: [Thumb] [Index] [Middle] [Ring] [Pinky] */
        .finger-pills {
            display: flex;
            gap: 6px;
            margin-top: 10px;
        }

        .pill {
            flex: 1;
            text-align: center;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 6px;
            padding: 6px 0;
            font-size: 0.78rem;
            font-weight: 700;
            color: var(--text-dim);
            transition: all 0.2s ease;
        }

        .pill.active-left {
            background: #ffb300;
            color: #000;
            box-shadow: 0 0 10px rgba(255, 179, 0, 0.6);
            border-color: #ffb300;
        }

        .pill.active-right {
            background: #00e5ff;
            color: #000;
            box-shadow: 0 0 10px rgba(0, 229, 255, 0.6);
            border-color: #00e5ff;
        }

        /* Gesture helper info */
        .gesture-legend {
            background: rgba(16, 23, 38, 0.5);
            border-radius: 10px;
            padding: 12px 16px;
            font-size: 0.85rem;
            color: var(--text-dim);
            line-height: 1.5;
        }
        .gesture-legend strong {
            color: var(--text-main);
        }
    </style>
</head>
<body>

    <!-- Header Bar -->
    <header class="header">
        <div class="header-title">
            <h1>AI HAND TRACKER &amp; LOVE GESTURE RECOGNITION</h1>
            <p>Real-Time MediaPipe 21-Landmark Detection, Strict Finger Counting &amp; Two-Hand Heart Gesture</p>
        </div>
        <div class="status-badges">
            <div class="badge">
                <span class="pulse-dot"></span>
                <span id="cam-status">CAMERA ONLINE</span>
            </div>
            <div class="badge" style="border-color: rgba(255, 42, 141, 0.4);">
                <span id="gesture-badge" style="color: #ff2a8d;">STANDBY</span>
            </div>
            <div class="badge" style="border-color: rgba(0, 229, 255, 0.4);">
                <span>FPS:</span>
                <span id="fps-val" style="color: #00e5ff;">--</span>
            </div>
            <div class="badge" style="border-color: rgba(0, 230, 118, 0.4);">
                <span>HANDS:</span>
                <span id="hands-count-badge" style="color: #00e676;">0 / 2</span>
            </div>
        </div>
    </header>

    <!-- Main Content Grid -->
    <main class="main-grid">
        <!-- Live Video Area -->
        <div>
            <div class="video-container">
                <div class="video-overlay-banner">● LIVE WEBCAM FEED</div>
                <div class="love-alert" id="love-alert">❤️ LOVE GESTURE DETECTED! ❤️</div>
                <img class="video-feed" src="/video_feed" alt="Real-Time Hand Tracking Stream" onerror="this.src=''; this.alt='Camera feed unavailable. Please check webcam connection.';">
            </div>

            <!-- Controls below stream -->
            <div class="video-controls">
                <button class="btn btn-reset" onclick="resetDetection()">⟳ Reset Counters</button>
                <button class="btn" onclick="toggleFlip()">⇄ Mirror View</button>
                <button class="btn" onclick="toggleSkeleton()">⚡ Toggle Skeleton</button>
            </div>
        </div>

        <!-- Metrics Dashboard Sidebar -->
        <aside class="metrics-sidebar">

            <!-- Total Fingers / Gesture Card -->
            <div class="card card-total" id="card-total-box">
                <div class="card-title">
                    <span id="total-title">Total Raised Fingers</span>
                    <span class="card-status status-active" id="total-status">0-10</span>
                </div>
                <div class="card-value total-glow" id="total-val">0</div>
                <p id="total-subtext" style="color: var(--text-dim); font-size: 0.95rem;">Show hands to start counting</p>
            </div>

            <!-- Left Hand Card -->
            <div class="card card-left">
                <div class="card-title">
                    <span>Left Hand</span>
                    <span class="card-status" id="lh-status">Searching...</span>
                </div>
                <div class="card-value left-glow" id="lh-val">--</div>
                <div class="finger-pills" id="lh-pills">
                    <div class="pill" title="Thumb">T</div>
                    <div class="pill" title="Index">I</div>
                    <div class="pill" title="Middle">M</div>
                    <div class="pill" title="Ring">R</div>
                    <div class="pill" title="Pinky">P</div>
                </div>
            </div>

            <!-- Right Hand Card -->
            <div class="card card-right">
                <div class="card-title">
                    <span>Right Hand</span>
                    <span class="card-status" id="rh-status">Searching...</span>
                </div>
                <div class="card-value right-glow" id="rh-val">--</div>
                <div class="finger-pills" id="rh-pills">
                    <div class="pill" title="Thumb">T</div>
                    <div class="pill" title="Index">I</div>
                    <div class="pill" title="Middle">M</div>
                    <div class="pill" title="Ring">R</div>
                    <div class="pill" title="Pinky">P</div>
                </div>
            </div>

            <!-- Instructions & Gestures -->
            <div class="gesture-legend">
                <strong>Intelligent Gestures:</strong><br>
                • <strong style="color: #ff2a8d;">Two-Hand Heart:</strong> Form heart with index &amp; thumbs → <strong>LOVE ❤️</strong><br>
                • <strong>Strict Finger Counting:</strong> Folded/bent fingers = 0<br>
                • <strong>Fist:</strong> 0 Fingers<br>
                • <strong>Peace:</strong> 2 Fingers<br>
                • <strong>High Five:</strong> 5 Fingers
            </div>
        </aside>
    </main>

    <script>
        // Poll live stats every 100ms
        async function updateStats() {
            try {
                const res = await fetch('/api/stats');
                if (!res.ok) return;
                const data = await res.json();

                // FPS & Hands
                document.getElementById('fps-val').innerText = data.fps;
                document.getElementById('hands-count-badge').innerText = data.num_hands + ' / 2';

                // Gesture Badge in Header
                const gBadge = document.getElementById('gesture-badge');
                if (data.love_detected) {
                    gBadge.innerText = "LOVE GESTURE ❤️";
                    gBadge.style.color = "#ff2a8d";
                } else if (data.num_hands > 0) {
                    gBadge.innerText = "FINGERS ACTIVE";
                    gBadge.style.color = "#00e676";
                } else {
                    gBadge.innerText = "STANDBY";
                    gBadge.style.color = "#94a3b8";
                }

                // Love Alert Floating Banner
                const loveAlert = document.getElementById('love-alert');
                const totalBox = document.getElementById('card-total-box');
                const totalVal = document.getElementById('total-val');
                const totalSub = document.getElementById('total-subtext');
                const totalTitle = document.getElementById('total-title');
                const totalStatus = document.getElementById('total-status');

                if (data.love_detected) {
                    loveAlert.style.display = 'block';
                    totalBox.className = "card card-total card-love-active";
                    totalTitle.innerText = "Gesture Priority";
                    totalStatus.innerText = "LOVE ❤️";
                    totalStatus.className = "card-status status-love";
                    totalVal.innerText = "LOVE ❤️";
                    totalVal.className = "card-value love-glow";
                    totalSub.innerText = "Two-Hand Heart Gesture Active!";
                    totalSub.style.color = "#ff2a8d";
                } else {
                    loveAlert.style.display = 'none';
                    totalBox.className = "card card-total";
                    totalTitle.innerText = "Total Raised Fingers";
                    totalStatus.innerText = "0-10";
                    totalStatus.className = "card-status status-active";
                    totalVal.innerText = data.total_fingers;
                    totalVal.className = "card-value total-glow";
                    totalSub.style.color = "var(--text-dim)";

                    if (data.num_hands === 0) {
                        totalSub.innerText = "Show hands to start counting";
                    } else if (data.total_fingers === 0) {
                        totalSub.innerText = "Closed Fist (0 fingers)";
                    } else if (data.total_fingers === 10) {
                        totalSub.innerText = "All 10 Fingers Raised!";
                    } else {
                        totalSub.innerText = data.total_fingers + " finger(s) detected";
                    }
                }

                // Left Hand
                const lhStatus = document.getElementById('lh-status');
                const lhVal = document.getElementById('lh-val');
                const lhPills = document.getElementById('lh-pills').children;
                if (data.has_left) {
                    lhStatus.innerText = "DETECTED";
                    lhStatus.className = "card-status status-active";
                    lhVal.innerText = data.left_count;
                } else {
                    lhStatus.innerText = "Searching...";
                    lhStatus.className = "card-status";
                    lhVal.innerText = "--";
                }

                // Right Hand
                const rhStatus = document.getElementById('rh-status');
                const rhVal = document.getElementById('rh-val');
                const rhPills = document.getElementById('rh-pills').children;
                if (data.has_right) {
                    rhStatus.innerText = "DETECTED";
                    rhStatus.className = "card-status status-active";
                    rhVal.innerText = data.right_count;
                } else {
                    rhStatus.innerText = "Searching...";
                    rhStatus.className = "card-status";
                    rhVal.innerText = "--";
                }

                // Reset pills
                for (let i = 0; i < 5; i++) {
                    lhPills[i].className = "pill";
                    rhPills[i].className = "pill";
                }

                // Activate specific finger pills
                if (data.hands_details) {
                    data.hands_details.forEach(h => {
                        const isLeft = h.handedness.toLowerCase() === 'left';
                        const targetPills = isLeft ? lhPills : rhPills;
                        const activeClass = isLeft ? 'pill active-left' : 'pill active-right';
                        if (h.fingers) {
                            h.fingers.forEach((isRaised, idx) => {
                                if (isRaised && targetPills[idx]) {
                                    targetPills[idx].className = activeClass;
                                }
                            });
                        }
                    });
                }

            } catch (err) {
                console.warn('Error fetching stats:', err);
            }
        }

        setInterval(updateStats, 100);

        async function resetDetection() {
            await fetch('/api/reset');
        }

        async function toggleFlip() {
            await fetch('/api/toggle_flip');
        }

        async function toggleSkeleton() {
            await fetch('/api/toggle_skeleton');
        }
    </script>
</body>
</html>
"""

def generate_frames():
    """Generator function that yields MJPEG video stream."""
    if not state.init_camera():
        # Yield a placeholder error frame if camera failed
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "CAMERA ERROR: Unable to access webcam",
            (40, 240),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
        _, jpeg = cv2.imencode(".jpg", placeholder)
        frame_bytes = jpeg.tobytes()
        while True:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            time.sleep(0.5)

    while state.running:
        with state.lock:
            if state.cap is None or not state.cap.isOpened():
                time.sleep(0.05)
                continue
            success, frame = state.cap.read()

        if not success or frame is None:
            time.sleep(0.01)
            continue

        state.update_fps()

        # Process frame
        processed_frame, hands_list = state.detector.find_hands(
            frame, flip_image=state.flip_image
        )

        counting_results = state.counter.count_all_hands(hands_list, apply_smoothing=True)

        # Draw hand skeleton and visual nodes
        for hand_info in hands_list:
            h_details = next(
                (h for h in counting_results["hands_details"] if h["handedness"] == hand_info["handedness"]),
                None,
            )
            raised_fingers = h_details["fingers"] if h_details else None
            cnt = h_details["total"] if h_details else None

            state.detector.draw_hand_visuals(
                processed_frame,
                hand_info,
                raised_fingers=raised_fingers,
                finger_count=cnt,
                draw_box=state.draw_box,
                draw_skeleton=state.draw_skeleton,
            )

        # Draw Love / Heart Gesture animated effect if detected
        if counting_results.get("love_detected", False):
            center = counting_results.get("love_center", (640, 360))
            heart_size = counting_results.get("love_size", 120.0)
            state.detector.draw_love_heart_effect(
                processed_frame, center=center, size=heart_size, anim_time=time.time()
            )

        # Update telemetry stats
        state.latest_stats = {
            "num_hands": counting_results["num_hands"],
            "total_fingers": counting_results["total_fingers"],
            "left_count": counting_results["left_count"],
            "right_count": counting_results["right_count"],
            "has_left": counting_results["has_left"],
            "has_right": counting_results["has_right"],
            "hands_details": counting_results["hands_details"],
            "love_detected": counting_results.get("love_detected", False),
            "gesture_status": counting_results.get("gesture_status", "Counting Fingers"),
            "love_confidence": counting_results.get("love_confidence", 0.0),
            "fps": state.fps,
            "camera_connected": True,
        }

        # Encode to JPEG
        ret, buffer = cv2.imencode(".jpg", processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/")
def index():
    return render_template_string(HTML_DASHBOARD)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/stats")
def api_stats():
    return jsonify(state.latest_stats)


@app.route("/api/reset")
def api_reset():
    state.counter.reset()
    return jsonify({"status": "ok", "message": "Counters reset successfully"})


@app.route("/api/toggle_flip")
def api_toggle_flip():
    state.flip_image = not state.flip_image
    return jsonify({"status": "ok", "flip_image": state.flip_image})


@app.route("/api/toggle_skeleton")
def api_toggle_skeleton():
    state.draw_skeleton = not state.draw_skeleton
    return jsonify({"status": "ok", "draw_skeleton": state.draw_skeleton})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n==================================================================")
    print(f"  AI HAND TRACKER & LOVE GESTURE WEB DASHBOARD IS RUNNING!")
    print(f"  Open in your web browser: http://localhost:{port}")
    print(f"  Or: http://127.0.0.1:{port}")
    print(f"==================================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
