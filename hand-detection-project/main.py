"""
Main Application: Real-Time Hand Detection, Tracking, and Finger Counting.
Author: Computer Vision Engineer
Technologies: OpenCV, MediaPipe, NumPy
"""

import os
import sys
import time
import math
import argparse
from typing import Optional, Tuple
import cv2
import numpy as np

# Import our custom modular components
from hand_detector import HandDetector
from finger_counter import FingerCounter


class HandTrackingApp:
    """
    Real-time Hand Tracking and Finger Counting application
    featuring a modern Cyberpunk/Glassmorphic Computer Vision dashboard.
    """

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        flip: bool = True,
        max_hands: int = 2,
    ):
        """
        Initialize the application.

        Args:
            camera_id: Integer index of the webcam (0 is default).
            width: Target frame width.
            height: Target frame height.
            flip: Whether to mirror the video feed horizontally.
            max_hands: Maximum number of hands to detect simultaneously (up to 2).
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.flip = flip
        self.max_hands = max_hands
        self.show_hud = True

        # FPS calculation variables
        self.prev_time = time.time()
        self.fps_list = []
        self.current_fps = 0.0

        # Reset notification visual effect
        self.reset_timer = 0.0

        # Initialize detector and counter
        print("[App] Initializing HandDetector...")
        self.detector = HandDetector(
            mode="video",
            max_hands=max_hands,
            detection_con=0.6,
            track_con=0.6,
        )
        print("[App] Initializing FingerCounter...")
        self.counter = FingerCounter(smooth_history=4)

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        """
        Open the webcam with robust fallback across indices.
        """
        indices_to_try = [self.camera_id]
        if self.camera_id != 0:
            indices_to_try.append(0)
        indices_to_try.extend([1, 2])

        # Remove duplicates while preserving order
        seen = set()
        unique_indices = []
        for idx in indices_to_try:
            if idx not in seen:
                seen.add(idx)
                unique_indices.append(idx)

        cap = None
        for idx in unique_indices:
            print(f"[App] Attempting to open webcam (index {idx})...")
            # Using DirectShow on Windows for fastest startup and minimal lag
            if sys.platform.startswith("win"):
                temp_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            else:
                temp_cap = cv2.VideoCapture(idx)

            if temp_cap.isOpened():
                ret, test_frame = temp_cap.read()
                if ret and test_frame is not None:
                    print(f"[App] Successfully connected to webcam at index {idx}.")
                    cap = temp_cap
                    self.camera_id = idx
                    break
                else:
                    temp_cap.release()

        if cap is None:
            return None

        # Configure preferred resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # Buffer size optimization for lowest latency
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        return cap

    def _calculate_fps(self) -> float:
        """Calculate smoothly averaged frames per second."""
        current_time = time.time()
        delta = current_time - self.prev_time
        self.prev_time = current_time

        if delta > 0:
            instant_fps = 1.0 / delta
            self.fps_list.append(instant_fps)
            if len(self.fps_list) > 15:
                self.fps_list.pop(0)
            self.current_fps = sum(self.fps_list) / len(self.fps_list)

        return self.current_fps

    @staticmethod
    def draw_glass_rect(
        img: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        bg_color: Tuple[int, int, int] = (16, 20, 28),
        border_color: Optional[Tuple[int, int, int]] = (50, 60, 80),
        alpha: float = 0.72,
        border_width: int = 1,
    ):
        """Draw a semi-transparent glassmorphic card on the image."""
        h_img, w_img, _ = img.shape
        x1 = max(0, min(x, w_img - 1))
        y1 = max(0, min(y, h_img - 1))
        x2 = max(0, min(x + w, w_img))
        y2 = max(0, min(y + h, h_img))

        if x2 <= x1 or y2 <= y1:
            return

        sub_roi = img[y1:y2, x1:x2]
        colored_rect = np.full_like(sub_roi, bg_color, dtype=np.uint8)
        blended = cv2.addWeighted(colored_rect, alpha, sub_roi, 1.0 - alpha, 0)
        img[y1:y2, x1:x2] = blended

        if border_color is not None and border_width > 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), border_color, border_width, cv2.LINE_AA)

    def draw_dashboard(
        self,
        img: np.ndarray,
        counting_results: dict,
        fps: float,
    ) -> np.ndarray:
        """
        Render a modern, high-tech CV HUD overlay:
        - Sleek Top Bar with Title, Live Status, and FPS
        - Left & Right Hand Metric Cards with large counts
        - Mini finger status indicators (Thumb, Index, Middle, Ring, Pinky)
        - Prominent Total Fingers Display
        - Bottom Control Bar
        """
        h, w, _ = img.shape
        num_hands = counting_results["num_hands"]
        left_count = counting_results["left_count"]
        right_count = counting_results["right_count"]
        has_left = counting_results["has_left"]
        has_right = counting_results["has_right"]
        total_fingers = counting_results["total_fingers"]

        # =========================================================
        # 1. TOP HEADER BAR
        # =========================================================
        header_h = 58
        self.draw_glass_rect(img, 12, 12, w - 24, header_h, bg_color=(14, 18, 26), border_color=(0, 180, 220), alpha=0.82)

        # Title
        cv2.putText(
            img,
            "AI HAND TRACKER & FINGER COUNTER",
            (28, 48),
            cv2.FONT_HERSHEY_DUPLEX,
            0.78,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Pulsing Live Feed Indicator
        pulse = int(180 + 75 * math.sin(time.time() * 5.0))
        live_dot_color = (0, pulse, 0)
        cv2.circle(img, (w - 380, 41), 6, live_dot_color, -1, cv2.LINE_AA)
        cv2.circle(img, (w - 380, 41), 9, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            "LIVE FEED",
            (w - 365, 47),
            cv2.FONT_HERSHEY_DUPLEX,
            0.52,
            (0, 255, 128),
            1,
            cv2.LINE_AA,
        )

        # Hands Detected Counter
        hands_badge_text = f"HANDS: {num_hands}/2"
        badge_color = (0, 255, 255) if num_hands > 0 else (140, 140, 140)
        cv2.putText(
            img,
            hands_badge_text,
            (w - 245, 47),
            cv2.FONT_HERSHEY_DUPLEX,
            0.58,
            badge_color,
            1,
            cv2.LINE_AA,
        )

        # Gesture Status Badge
        is_love = counting_results.get("love_detected", False)
        if is_love:
            g_badge_text = "LOVE GESTURE ❤️"
            g_badge_color = (180, 50, 255)
        elif num_hands > 0:
            g_badge_text = "FINGERS"
            g_badge_color = (0, 230, 120)
        else:
            g_badge_text = "STANDBY"
            g_badge_color = (140, 140, 140)

        cv2.putText(
            img,
            g_badge_text,
            (w - 480, 47),
            cv2.FONT_HERSHEY_DUPLEX,
            0.52,
            g_badge_color,
            1,
            cv2.LINE_AA,
        )

        # FPS Badge
        fps_color = (0, 255, 100) if fps >= 25 else ((0, 200, 255) if fps >= 15 else (60, 60, 255))
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            img,
            fps_text,
            (w - 110, 47),
            cv2.FONT_HERSHEY_DUPLEX,
            0.58,
            fps_color,
            2,
            cv2.LINE_AA,
        )

        # =========================================================
        # 2. LEFT SIDE PANEL: LEFT HAND CARD
        # =========================================================
        card_w = 210
        card_h = 160
        card_y = 82

        # Left Hand Card
        lh_border = (255, 180, 0) if has_left else (60, 70, 80)
        self.draw_glass_rect(img, 16, card_y, card_w, card_h, bg_color=(18, 22, 32), border_color=lh_border, alpha=0.8)

        # Header
        cv2.putText(img, "LEFT HAND", (28, card_y + 26), cv2.FONT_HERSHEY_DUPLEX, 0.58, (255, 200, 50), 1, cv2.LINE_AA)
        status_txt = "DETECTED" if has_left else "SEARCHING..."
        status_col = (0, 255, 128) if has_left else (120, 120, 130)
        cv2.putText(img, status_txt, (28, card_y + 44), cv2.FONT_HERSHEY_PLAIN, 0.9, status_col, 1, cv2.LINE_AA)

        # Finger count large number
        cnt_str = str(left_count) if has_left else "--"
        cv2.putText(img, cnt_str, (32, card_y + 110), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, "Fingers", (92, card_y + 104), cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        # Mini individual finger badges: [T] [I] [M] [R] [P]
        left_details = next((h for h in counting_results["hands_details"] if h["handedness"].lower() == "left"), None)
        finger_letters = ["T", "I", "M", "R", "P"]
        for f_idx, letter in enumerate(finger_letters):
            bx = 28 + f_idx * 34
            by = card_y + 126
            bw, bh = 26, 22
            is_active = left_details and left_details["fingers"][f_idx]
            bg = (0, 180, 240) if is_active else (35, 40, 50)
            fg = (0, 0, 0) if is_active else (150, 150, 160)
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), bg, -1)
            cv2.putText(img, letter, (bx + 7, by + 16), cv2.FONT_HERSHEY_DUPLEX, 0.45, fg, 1, cv2.LINE_AA)

        # =========================================================
        # 3. RIGHT SIDE PANEL: RIGHT HAND CARD
        # =========================================================
        rh_x = w - card_w - 16
        rh_border = (0, 220, 255) if has_right else (60, 70, 80)
        self.draw_glass_rect(img, rh_x, card_y, card_w, card_h, bg_color=(18, 22, 32), border_color=rh_border, alpha=0.8)

        # Header
        cv2.putText(img, "RIGHT HAND", (rh_x + 12, card_y + 26), cv2.FONT_HERSHEY_DUPLEX, 0.58, (0, 220, 255), 1, cv2.LINE_AA)
        r_status = "DETECTED" if has_right else "SEARCHING..."
        r_col = (0, 255, 128) if has_right else (120, 120, 130)
        cv2.putText(img, r_status, (rh_x + 12, card_y + 44), cv2.FONT_HERSHEY_PLAIN, 0.9, r_col, 1, cv2.LINE_AA)

        # Finger count large number
        r_cnt_str = str(right_count) if has_right else "--"
        cv2.putText(img, r_cnt_str, (rh_x + 16, card_y + 110), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, "Fingers", (rh_x + 76, card_y + 104), cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        # Mini individual finger badges: [T] [I] [M] [R] [P]
        right_details = next((h for h in counting_results["hands_details"] if h["handedness"].lower() == "right"), None)
        for f_idx, letter in enumerate(finger_letters):
            bx = rh_x + 12 + f_idx * 34
            by = card_y + 126
            bw, bh = 26, 22
            is_active = right_details and right_details["fingers"][f_idx]
            bg = (0, 230, 120) if is_active else (35, 40, 50)
            fg = (0, 0, 0) if is_active else (150, 150, 160)
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), bg, -1)
            cv2.putText(img, letter, (bx + 7, by + 16), cv2.FONT_HERSHEY_DUPLEX, 0.45, fg, 1, cv2.LINE_AA)

        # =========================================================
        # 4. CENTER TOP: PROMINENT TOTAL FINGERS PILL / LOVE BANNER
        # =========================================================
        tot_w = 340
        tot_h = 80
        tot_x = int((w - tot_w) / 2)
        tot_y = card_y

        if is_love:
            tot_border = (180, 50, 255)
            self.draw_glass_rect(img, tot_x, tot_y, tot_w, tot_h, bg_color=(25, 12, 35), border_color=tot_border, alpha=0.92, border_width=2)

            cv2.putText(
                img,
                "GESTURE RECOGNITION",
                (tot_x + 18, tot_y + 24),
                cv2.FONT_HERSHEY_DUPLEX,
                0.50,
                (200, 180, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.putText(
                img,
                "LOVE",
                (tot_x + 22, tot_y + 68),
                cv2.FONT_HERSHEY_DUPLEX,
                1.5,
                (180, 50, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                "<3",
                (tot_x + 160, tot_y + 68),
                cv2.FONT_HERSHEY_DUPLEX,
                1.4,
                (70, 70, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                "Heart Gesture Active!",
                (tot_x + 215, tot_y + 60),
                cv2.FONT_HERSHEY_DUPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            tot_border = (0, 255, 128) if total_fingers > 0 else (60, 70, 90)
            self.draw_glass_rect(img, tot_x, tot_y, tot_w, tot_h, bg_color=(12, 16, 24), border_color=tot_border, alpha=0.88, border_width=2)

            # Total fingers label
            cv2.putText(
                img,
                "TOTAL RAISED FINGERS",
                (tot_x + 18, tot_y + 24),
                cv2.FONT_HERSHEY_DUPLEX,
                0.52,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

            # Large prominent number
            tot_str = str(total_fingers)
            cv2.putText(
                img,
                tot_str,
                (tot_x + 24, tot_y + 68),
                cv2.FONT_HERSHEY_DUPLEX,
                1.6,
                (0, 255, 255),
                3,
                cv2.LINE_AA,
            )

            # Visual mini bars / status text
            if total_fingers == 0 and num_hands > 0:
                sub_info = "Fist / 0 Fingers"
            elif total_fingers == 10:
                sub_info = "All 10 Fingers Raised!"
            elif num_hands > 0:
                sub_info = f"{total_fingers} finger{'s' if total_fingers > 1 else ''} active"
            else:
                sub_info = "Show hands to camera"

            cv2.putText(
                img,
                sub_info,
                (tot_x + 85, tot_y + 60),
                cv2.FONT_HERSHEY_DUPLEX,
                0.54,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # =========================================================
        # 5. BOTTOM CONTROL BAR
        # =========================================================
        bar_h = 36
        bar_y = h - bar_h - 12
        self.draw_glass_rect(img, 16, bar_y, w - 32, bar_h, bg_color=(14, 18, 26), border_color=(50, 60, 80), alpha=0.85)

        controls_text = "[Q] Quit Application    |    [R] Reset Counters    |    [H] Toggle HUD Overlay"
        cv2.putText(
            img,
            controls_text,
            (32, bar_y + 24),
            cv2.FONT_HERSHEY_DUPLEX,
            0.50,
            (180, 200, 220),
            1,
            cv2.LINE_AA,
        )

        # Show prompt if no hands detected
        if num_hands == 0:
            no_hand_txt = "Raise your hand in front of the camera"
            (nh_w, nh_h), _ = cv2.getTextSize(no_hand_txt, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
            nh_x = int((w - nh_w) / 2)
            nh_y = int(h / 2) + 80
            self.draw_glass_rect(img, nh_x - 16, nh_y - 28, nh_w + 32, 42, bg_color=(20, 25, 35), border_color=(0, 200, 255), alpha=0.7)
            cv2.putText(img, no_hand_txt, (nh_x, nh_y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)

        # =========================================================
        # 6. RESET NOTIFICATION FLASH BANNER
        # =========================================================
        if time.time() - self.reset_timer < 1.2:
            banner_w = 280
            banner_h = 44
            bx = int((w - banner_w) / 2)
            by = tot_y + tot_h + 16
            self.draw_glass_rect(img, bx, by, banner_w, banner_h, bg_color=(0, 100, 60), border_color=(0, 255, 128), alpha=0.9, border_width=2)
            cv2.putText(img, "DETECTION RESET", (bx + 38, by + 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        return img

    def run(self, max_frames: Optional[int] = None):
        """
        Run the main real-time detection and counting loop.

        Args:
            max_frames: Optional integer limit for testing / verification.
        """
        print("\n=======================================================")
        print("  AI HAND TRACKER & REAL-TIME FINGER COUNTER STARTED")
        print("=======================================================")
        print(" Controls:")
        print("   - Press 'Q' or 'q' to Quit")
        print("   - Press 'R' or 'r' to Reset detection buffers")
        print("   - Press 'H' or 'h' to Toggle HUD Dashboard")
        print("=======================================================\n")

        cap = self._open_camera()
        if cap is None:
            print(
                "\n[ERROR] Unable to open webcam.\n"
                "  - Check if another application (Zoom, Teams, Camera app) is using it.\n"
                "  - Check camera permissions in Windows Settings -> Privacy -> Camera.\n"
                "  - If you have an external webcam, try passing --camera-id 1 or 2.\n"
            )
            return

        window_name = "AI Hand Tracking & Finger Counting Dashboard"
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, self.width, self.height)
        except Exception as e:
            print(f"[Warning] GUI Window setup notice: {e}")

        frame_count = 0
        try:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    print("[Warning] Blank frame received from webcam. Retrying...")
                    time.sleep(0.01)
                    continue

                frame_count += 1

                # 1. Detect hands and extract 21 landmarks
                processed_frame, hands_list = self.detector.find_hands(
                    frame, flip_image=self.flip
                )

                # 2. Count raised fingers
                counting_results = self.counter.count_all_hands(hands_list, apply_smoothing=True)

                # 3. Draw in-frame hand graphics (skeleton, landmarks, halo on raised tips)
                for hand_info in hands_list:
                    # Find matching counting details
                    h_details = next(
                        (h for h in counting_results["hands_details"] if h["handedness"] == hand_info["handedness"]),
                        None,
                    )
                    raised_fingers = h_details["fingers"] if h_details else None
                    cnt = h_details["total"] if h_details else None

                    self.detector.draw_hand_visuals(
                        processed_frame,
                        hand_info,
                        raised_fingers=raised_fingers,
                        finger_count=cnt,
                        draw_box=True,
                        draw_skeleton=True,
                    )

                # 3b. Draw Love / Heart Gesture animated effect if detected
                if counting_results.get("love_detected", False):
                    center = counting_results.get("love_center", (int(self.width / 2), int(self.height / 2)))
                    heart_size = counting_results.get("love_size", 120.0)
                    self.detector.draw_love_heart_effect(
                        processed_frame, center=center, size=heart_size, anim_time=time.time()
                    )

                # 4. Calculate FPS
                fps = self._calculate_fps()

                # 5. Draw sleek CV Dashboard HUD
                if self.show_hud:
                    processed_frame = self.draw_dashboard(
                        processed_frame, counting_results, fps
                    )

                # 6. Display output window
                cv2.imshow(window_name, processed_frame)

                # Check if testing frame limit reached
                if max_frames is not None and frame_count >= max_frames:
                    print(f"[App] Reached max_frames={max_frames}. Ending test run.")
                    break

                # 7. Keyboard event handling
                key = cv2.waitKey(1) & 0xFF
                if key in [ord("q"), ord("Q"), 27]:  # 'Q', 'q', or ESC
                    print("[App] Quit command received. Exiting...")
                    break
                elif key in [ord("r"), ord("R")]:
                    print("[App] Resetting detection buffers...")
                    self.counter.reset()
                    self.reset_timer = time.time()
                elif key in [ord("h"), ord("H")]:
                    self.show_hud = not self.show_hud
                    print(f"[App] HUD Dashboard toggled: {'ON' if self.show_hud else 'OFF'}")

        except KeyboardInterrupt:
            print("\n[App] Interrupted by user.")
        finally:
            print("[App] Cleaning up and releasing camera resources...")
            cap.release()
            cv2.destroyAllWindows()
            self.detector.close()
            print("[App] Done. Goodbye!")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-Time Hand Detection, Tracking, and Finger Counting"
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Display width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Display height (default: 720)",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Do not mirror the camera feed horizontally",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        choices=[1, 2],
        help="Maximum hands to detect simultaneously (default: 2)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run self-test mode with synthetic verification",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.test:
        print("[Self-Test] Running synthetic automated test pipeline...")
        from test_pipeline import run_verification_test
        run_verification_test()
    else:
        app = HandTrackingApp(
            camera_id=args.camera_id,
            width=args.width,
            height=args.height,
            flip=not args.no_flip,
            max_hands=args.max_hands,
        )
        app.run()
