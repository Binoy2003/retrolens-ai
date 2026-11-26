"""
Hand Detector Module using MediaPipe and OpenCV.
Supports both modern MediaPipe Tasks API (v0.10.14+ / v1.x) and legacy Solutions API.
"""

import os
import sys
import time
import math
import urllib.request
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

# Landmark Indices Constants
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Standard connections between the 21 hand landmarks
HAND_CONNECTIONS = [
    # Thumb
    (WRIST, THUMB_CMC),
    (THUMB_CMC, THUMB_MCP),
    (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    # Index finger
    (WRIST, INDEX_MCP),
    (INDEX_MCP, INDEX_PIP),
    (INDEX_PIP, INDEX_DIP),
    (INDEX_DIP, INDEX_TIP),
    # Middle finger
    (INDEX_MCP, MIDDLE_MCP),
    (MIDDLE_MCP, MIDDLE_PIP),
    (MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_DIP, MIDDLE_TIP),
    # Ring finger
    (MIDDLE_MCP, RING_MCP),
    (RING_MCP, RING_PIP),
    (RING_PIP, RING_DIP),
    (RING_DIP, RING_TIP),
    # Pinky
    (RING_MCP, PINKY_MCP),
    (PINKY_MCP, PINKY_PIP),
    (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    # Palm base connection
    (WRIST, PINKY_MCP),
]

MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


class HandDetector:
    """
    Robust real-time hand detector supporting MediaPipe Tasks API and Solutions API.
    Identifies 21 3D hand landmarks, handedness (Left/Right), bounding boxes,
    and provides sleek visual rendering.
    """

    def __init__(
        self,
        mode: str = "video",
        max_hands: int = 2,
        detection_con: float = 0.5,
        track_con: float = 0.5,
        model_path: Optional[str] = None,
    ):
        """
        Initialize the HandDetector.

        Args:
            mode: 'video' for real-time video stream or 'image' for single frames.
            max_hands: Maximum number of hands to detect simultaneously (1 or 2).
            detection_con: Minimum hand detection confidence threshold (0.0 to 1.0).
            track_con: Minimum tracking confidence threshold (0.0 to 1.0).
            model_path: Optional path to hand_landmarker.task model file.
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con
        self.start_time = time.time()
        self.frame_index = 0

        # Detect which MediaPipe API is available
        import mediapipe as mp
        self.mp = mp

        self.use_tasks_api = False
        self.landmarker = None
        self.solutions_hands = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            # Legacy Solutions API (MediaPipe <= 0.10.x on Python 3.8-3.12)
            self.use_tasks_api = False
            self.mp_hands = mp.solutions.hands
            self.solutions_hands = self.mp_hands.Hands(
                static_image_mode=(mode != "video"),
                max_num_hands=max_hands,
                min_detection_confidence=detection_con,
                min_tracking_confidence=track_con,
            )
            self.mp_draw = mp.solutions.drawing_utils
            print("[HandDetector] Initialized using MediaPipe Solutions API.")
        else:
            # Modern MediaPipe Tasks API (MediaPipe >= 0.10.14 / 1.x)
            self.use_tasks_api = True
            self._init_tasks_api(model_path)
            print("[HandDetector] Initialized using MediaPipe Tasks Vision API.")

    def _init_tasks_api(self, model_path: Optional[str] = None):
        """Initialize MediaPipe Tasks Vision HandLandmarker."""
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )

        # Resolve model path
        if model_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            assets_dir = os.path.join(base_dir, "assets")
            os.makedirs(assets_dir, exist_ok=True)
            model_path = os.path.join(assets_dir, "hand_landmarker.task")

        # Automatically download model if missing
        if not os.path.exists(model_path):
            print(f"[HandDetector] Model file not found at {model_path}.")
            print(f"[HandDetector] Downloading official HandLandmarker model from Google...")
            try:
                urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, model_path)
                print(f"[HandDetector] Model successfully downloaded ({os.path.getsize(model_path)} bytes).")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download MediaPipe hand model: {e}\n"
                    f"Please download manually from {MODEL_DOWNLOAD_URL} and place at {model_path}"
                )

        running_mode = (
            RunningMode.VIDEO if self.mode == "video" else RunningMode.IMAGE
        )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.detection_con,
            min_hand_presence_confidence=self.detection_con,
            min_tracking_confidence=self.track_con,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

    def find_hands(
        self, img: np.ndarray, flip_image: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Process an image frame, detect hands, and extract landmarks and metadata.

        Args:
            img: Input BGR image from OpenCV / webcam.
            flip_image: Whether to flip the image horizontally for natural mirror view.

        Returns:
            processed_img: The BGR frame (flipped if flip_image is True).
            hands_list: List of detected hand dictionaries containing:
                - 'landmarks': 21 (x, y, z) pixel coordinates
                - 'normalized_landmarks': 21 (nx, ny, nz) floats [0.0 - 1.0]
                - 'handedness': 'Left' or 'Right'
                - 'score': confidence float
                - 'bbox': (x_min, y_min, width, height)
                - 'center': (center_x, center_y)
        """
        if img is None:
            return img, []

        if flip_image:
            img = cv2.flip(img, 1)

        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        hands_list = []

        if self.use_tasks_api:
            mp_image = self.mp.Image(
                image_format=self.mp.ImageFormat.SRGB, data=img_rgb
            )
            if self.mode == "video":
                # MediaPipe video mode requires strictly monotonically increasing timestamp in ms
                timestamp_ms = int((time.time() - self.start_time) * 1000)
                # Safeguard against timestamp collision on very fast calls
                if hasattr(self, "_last_ts") and timestamp_ms <= self._last_ts:
                    timestamp_ms = self._last_ts + 1
                self._last_ts = timestamp_ms

                results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            else:
                results = self.landmarker.detect(mp_image)

            if results.hand_landmarks:
                for idx, hand_lms in enumerate(results.hand_landmarks):
                    # Handedness extraction
                    raw_label = "Right"
                    score = 1.0
                    if idx < len(results.handedness) and len(results.handedness[idx]) > 0:
                        cat = results.handedness[idx][0]
                        raw_label = cat.category_name
                        score = float(cat.score)

                    # When the image is horizontally mirrored (flip_image=True),
                    # MediaPipe sees the mirrored hand. Therefore, invert the classification
                    # so that the user's actual physical hand is accurately reported.
                    if flip_image:
                        handedness_label = "Left" if raw_label.lower() == "right" else "Right"
                    else:
                        handedness_label = raw_label

                    pixel_landmarks = []
                    norm_landmarks = []
                    x_list, y_list = [], []

                    for lm in hand_lms:
                        px = int(lm.x * w)
                        py = int(lm.y * h)
                        pz = float(lm.z * w)
                        pixel_landmarks.append((px, py, pz))
                        norm_landmarks.append((lm.x, lm.y, lm.z))
                        x_list.append(px)
                        y_list.append(py)

                    # Calculate bounding box with padding
                    pad = 20
                    xmin = max(0, min(x_list) - pad)
                    ymin = max(0, min(y_list) - pad)
                    xmax = min(w, max(x_list) + pad)
                    ymax = min(h, max(y_list) + pad)
                    bbox = (xmin, ymin, xmax - xmin, ymax - ymin)

                    # Approximate palm center from wrist and middle MCP
                    cx = int((pixel_landmarks[WRIST][0] + pixel_landmarks[MIDDLE_MCP][0]) / 2)
                    cy = int((pixel_landmarks[WRIST][1] + pixel_landmarks[MIDDLE_MCP][1]) / 2)

                    hands_list.append({
                        "id": idx,
                        "landmarks": pixel_landmarks,
                        "normalized_landmarks": norm_landmarks,
                        "handedness": handedness_label,
                        "score": score,
                        "bbox": bbox,
                        "center": (cx, cy),
                    })

        else:
            # Solutions API fallback
            results = self.solutions_hands.process(img_rgb)
            if results.multi_hand_landmarks:
                for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                    raw_label = "Right"
                    score = 1.0
                    if results.multi_handedness and idx < len(results.multi_handedness):
                        cls = results.multi_handedness[idx].classification[0]
                        raw_label = cls.label
                        score = float(cls.score)

                    if flip_image:
                        handedness_label = "Left" if raw_label.lower() == "right" else "Right"
                    else:
                        handedness_label = raw_label

                    pixel_landmarks = []
                    norm_landmarks = []
                    x_list, y_list = [], []

                    for lm in hand_lms.landmark:
                        px = int(lm.x * w)
                        py = int(lm.y * h)
                        pz = float(lm.z * w)
                        pixel_landmarks.append((px, py, pz))
                        norm_landmarks.append((lm.x, lm.y, lm.z))
                        x_list.append(px)
                        y_list.append(py)

                    pad = 20
                    xmin = max(0, min(x_list) - pad)
                    ymin = max(0, min(y_list) - pad)
                    xmax = min(w, max(x_list) + pad)
                    ymax = min(h, max(y_list) + pad)
                    bbox = (xmin, ymin, xmax - xmin, ymax - ymin)

                    cx = int((pixel_landmarks[WRIST][0] + pixel_landmarks[MIDDLE_MCP][0]) / 2)
                    cy = int((pixel_landmarks[WRIST][1] + pixel_landmarks[MIDDLE_MCP][1]) / 2)

                    hands_list.append({
                        "id": idx,
                        "landmarks": pixel_landmarks,
                        "normalized_landmarks": norm_landmarks,
                        "handedness": handedness_label,
                        "score": score,
                        "bbox": bbox,
                        "center": (cx, cy),
                    })

        return img, hands_list

    def draw_hand_visuals(
        self,
        img: np.ndarray,
        hand_info: Dict[str, Any],
        raised_fingers: Optional[List[bool]] = None,
        finger_count: Optional[int] = None,
        draw_box: bool = True,
        draw_skeleton: bool = True,
    ) -> np.ndarray:
        """
        Draw a stylish modern CV visualization on the hand:
        - Sleek connection bones with joint nodes
        - Green landmark circles
        - Glowing halo / rings on raised finger tips
        - Smooth bounding box with corner reticles and badge
        """
        lms = hand_info["landmarks"]
        handedness = hand_info.get("handedness", "Hand")
        score = hand_info.get("score", 1.0)
        bbox = hand_info["bbox"]

        # 1. Draw Skeleton Connections
        if draw_skeleton:
            # Color scheme:
            # Left hand: Cyan / Blue tint
            # Right hand: Emerald / Lime tint
            if handedness.lower() == "left":
                bone_color = (255, 200, 50)  # Bright Cyan-Blue (BGR)
                joint_color = (0, 255, 128)  # Spring green
            else:
                bone_color = (80, 230, 120)  # Emerald green (BGR)
                joint_color = (0, 255, 100)  # Bright green

            # Draw bones
            for p1_idx, p2_idx in HAND_CONNECTIONS:
                pt1 = (lms[p1_idx][0], lms[p1_idx][1])
                pt2 = (lms[p2_idx][0], lms[p2_idx][1])
                cv2.line(img, pt1, pt2, (30, 30, 30), 4, cv2.LINE_AA)  # Shadow
                cv2.line(img, pt1, pt2, bone_color, 2, cv2.LINE_AA)   # Main line

            # Draw landmark joint nodes
            for i, lm in enumerate(lms):
                pt = (lm[0], lm[1])
                # Joint outer circle
                cv2.circle(img, pt, 5, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(img, pt, 4, joint_color, -1, cv2.LINE_AA)
                cv2.circle(img, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)

            # Tip indices: Thumb (4), Index (8), Middle (12), Ring (16), Pinky (20)
            tip_indices = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

            # 2. Highlight Raised Fingers
            if raised_fingers is not None:
                for idx, is_raised in enumerate(raised_fingers):
                    tip_idx = tip_indices[idx]
                    pt = (lms[tip_idx][0], lms[tip_idx][1])
                    if is_raised:
                        # Draw glowing concentric rings around raised finger tip
                        cv2.circle(img, pt, 14, (0, 255, 255), 2, cv2.LINE_AA)  # Yellow glow ring
                        cv2.circle(img, pt, 10, (50, 255, 50), 2, cv2.LINE_AA)  # Green ring
                        cv2.circle(img, pt, 6, (0, 255, 255), -1, cv2.LINE_AA)  # Core
                        cv2.circle(img, pt, 2, (255, 255, 255), -1, cv2.LINE_AA) # Center spark
                    else:
                        # Curled finger: subtle red/grey indicator
                        cv2.circle(img, pt, 6, (60, 60, 180), -1, cv2.LINE_AA)

        # 3. Draw Bounding Box and Badge
        if draw_box:
            bx, by, bw, bh = bbox
            h_img, w_img, _ = img.shape
            bx = max(5, min(bx, w_img - 10))
            by = max(5, min(by, h_img - 10))
            bw = min(bw, w_img - bx - 5)
            bh = min(bh, h_img - by - 5)

            # Rounded / corner reticle box
            corner_len = min(25, int(bw * 0.2), int(bh * 0.2))
            box_color = (0, 220, 255) if handedness.lower() == "right" else (255, 180, 0)

            # Draw delicate box boundary
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (60, 60, 60), 1, cv2.LINE_AA)

            # Draw highlighted corner accents
            # Top-Left
            cv2.line(img, (bx, by), (bx + corner_len, by), box_color, 3, cv2.LINE_AA)
            cv2.line(img, (bx, by), (bx, by + corner_len), box_color, 3, cv2.LINE_AA)
            # Top-Right
            cv2.line(img, (bx + bw, by), (bx + bw - corner_len, by), box_color, 3, cv2.LINE_AA)
            cv2.line(img, (bx + bw, by), (bx + bw, by + corner_len), box_color, 3, cv2.LINE_AA)
            # Bottom-Left
            cv2.line(img, (bx, by + bh), (bx + corner_len, by + bh), box_color, 3, cv2.LINE_AA)
            cv2.line(img, (bx, by + bh), (bx, by + bh - corner_len), box_color, 3, cv2.LINE_AA)
            # Bottom-Right
            cv2.line(img, (bx + bw, by + bh), (bx + bw - corner_len, by + bh), box_color, 3, cv2.LINE_AA)
            cv2.line(img, (bx + bw, by + bh), (bx + bw, by + bh - corner_len), box_color, 3, cv2.LINE_AA)

            # Hand label pill badge
            count_str = f": {finger_count}" if finger_count is not None else ""
            badge_text = f"{handedness} Hand{count_str}"
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.55
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(badge_text, font, font_scale, thickness)

            badge_y = max(th + 14, by - 8)
            badge_x = bx

            # Semi-transparent badge background
            badge_bg = (24, 28, 36)
            cv2.rectangle(
                img,
                (badge_x, badge_y - th - 8),
                (badge_x + tw + 16, badge_y + 4),
                badge_bg,
                -1,
            )
            cv2.rectangle(
                img,
                (badge_x, badge_y - th - 8),
                (badge_x + tw + 16, badge_y + 4),
                box_color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                badge_text,
                (badge_x + 8, badge_y - 3),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        return img

    @staticmethod
    def draw_love_heart_effect(
        img: np.ndarray,
        center: Tuple[int, int],
        size: float = 110.0,
        anim_time: float = 0.0,
    ) -> np.ndarray:
        """
        Draw a glowing, pulsing procedural heart animation in OpenCV:
        - Parametric cardioid curve
        - Multi-layered neon glow (Purple -> Hot Crimson -> Bright White)
        - Dynamic pulsating scale
        """
        cx, cy = center
        h_img, w_img, _ = img.shape
        if cx <= 0 or cy <= 0 or cx >= w_img or cy >= h_img:
            cx, cy = int(w_img / 2), int(h_img / 2)

        # Pulse scale
        pulse = 1.0 + 0.12 * math.sin(anim_time * 6.0)
        s = max(2.0, (size / 18.0) * pulse)

        # Generate parametric heart curve points
        # x(t) = 16 * sin^3(t)
        # y(t) = -(13 * cos(t) - 5 * cos(2t) - 2 * cos(3t) - cos(4t))
        pts = []
        num_points = 64
        for i in range(num_points):
            t = (2.0 * math.pi * i) / num_points
            hx = 16.0 * (math.sin(t) ** 3)
            hy = -(
                13.0 * math.cos(t)
                - 5.0 * math.cos(2.0 * t)
                - 2.0 * math.cos(3.0 * t)
                - math.cos(4.0 * t)
            )
            px = int(cx + hx * s)
            py = int(cy + hy * s)
            pts.append((px, py))

        poly_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

        # Semi-transparent filled heart
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly_pts], (70, 20, 190))  # Crimson-pink fill
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

        # Multi-layer neon glowing outline
        cv2.polylines(img, [poly_pts], True, (160, 50, 255), 8, cv2.LINE_AA)  # Outer glow
        cv2.polylines(img, [poly_pts], True, (70, 70, 255), 4, cv2.LINE_AA)   # Vibrant crimson
        cv2.polylines(img, [poly_pts], True, (240, 220, 255), 2, cv2.LINE_AA) # Core highlight

        # Heart center spark
        cv2.circle(img, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 10, (180, 50, 255), 2, cv2.LINE_AA)

        return img

    def close(self):
        """Release MediaPipe resources."""
        if self.landmarker is not None and hasattr(self.landmarker, "close"):
            try:
                self.landmarker.close()
            except Exception:
                pass
        if self.solutions_hands is not None and hasattr(self.solutions_hands, "close"):
            try:
                self.solutions_hands.close()
            except Exception:
                pass
