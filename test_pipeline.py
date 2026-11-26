"""
Comprehensive Verification and Test Pipeline for Hand Detection,
Strict Finger Counting, and Two-Hand Love Gesture Recognition.
Tests all scenarios specified in the project requirements.
"""

import sys
import os
import cv2
import numpy as np
from hand_detector import HandDetector
from finger_counter import FingerCounter


def create_synthetic_hand_landmarks(
    handedness: str = "Right",
    raised_pattern: list = None,
    origin_x: int = 320,
    origin_y: int = 400,
    scale: float = 1.0,
):
    """
    Generate realistic 21-landmark coordinates for a synthetic hand.
    raised_pattern: list of 5 booleans [Thumb, Index, Middle, Ring, Pinky]
    """
    if raised_pattern is None:
        raised_pattern = [False, True, True, False, False]  # 2 fingers (peace sign)

    wrist = (origin_x, origin_y, 0.0)
    dir_factor = -1.0 if handedness.lower() == "right" else 1.0

    # Thumb
    thumb_raised = raised_pattern[0]
    t_cmc = (origin_x + int(dir_factor * 25 * scale), origin_y - int(30 * scale), 0.0)
    t_mcp = (origin_x + int(dir_factor * 50 * scale), origin_y - int(60 * scale), 0.0)
    if thumb_raised:
        # Extended outward laterally
        t_ip = (origin_x + int(dir_factor * 80 * scale), origin_y - int(85 * scale), 0.0)
        t_tip = (origin_x + int(dir_factor * 105 * scale), origin_y - int(105 * scale), 0.0)
    else:
        # Folded across palm
        t_ip = (origin_x + int(dir_factor * 35 * scale), origin_y - int(68 * scale), 0.0)
        t_tip = (origin_x + int(dir_factor * 20 * scale), origin_y - int(72 * scale), 0.0)

    # 4 Fingers: Index, Middle, Ring, Pinky
    finger_configs = [
        (-dir_factor * 30, -110, raised_pattern[1]),  # Index
        (-dir_factor * 10, -125, raised_pattern[2]),  # Middle
        (dir_factor * 12, -115, raised_pattern[3]),   # Ring
        (dir_factor * 32, -95, raised_pattern[4]),    # Pinky
    ]

    all_finger_lms = []
    for mcp_dx, mcp_dy, is_up in finger_configs:
        mcp = (origin_x + int(mcp_dx * scale), origin_y + int(mcp_dy * scale), 0.0)
        pip_dy = mcp_dy - 40
        pip = (origin_x + int(mcp_dx * scale), origin_y + int(pip_dy * scale), 0.0)

        if is_up:
            # Fully straight and extended
            dip = (origin_x + int(mcp_dx * scale), origin_y + int((pip_dy - 35) * scale), 0.0)
            tip = (origin_x + int(mcp_dx * scale), origin_y + int((pip_dy - 70) * scale), 0.0)
        else:
            # Curled into fist: tip bends down toward palm
            dip = (origin_x + int(mcp_dx * scale), origin_y + int((pip_dy + 15) * scale), 0.0)
            tip = (origin_x + int(mcp_dx * scale), origin_y + int((pip_dy + 35) * scale), 0.0)

        all_finger_lms.extend([mcp, pip, dip, tip])

    lms = [
        wrist,
        t_cmc, t_mcp, t_ip, t_tip,
        all_finger_lms[0], all_finger_lms[1], all_finger_lms[2], all_finger_lms[3],   # Index
        all_finger_lms[4], all_finger_lms[5], all_finger_lms[6], all_finger_lms[7],   # Middle
        all_finger_lms[8], all_finger_lms[9], all_finger_lms[10], all_finger_lms[11], # Ring
        all_finger_lms[12], all_finger_lms[13], all_finger_lms[14], all_finger_lms[15] # Pinky
    ]

    xs = [p[0] for p in lms]
    ys = [p[1] for p in lms]
    bbox = (min(xs) - 15, min(ys) - 15, max(xs) - min(xs) + 30, max(ys) - min(ys) + 30)

    return {
        "landmarks": lms,
        "normalized_landmarks": [(p[0] / 640.0, p[1] / 480.0, 0.0) for p in lms],
        "handedness": handedness,
        "score": 0.98,
        "bbox": bbox,
        "center": (origin_x, origin_y - 80),
    }


def create_two_hand_heart_landmarks():
    """
    Generate synthetic landmarks for two hands forming a Love/Heart gesture.
    Left hand is on left, Right hand is on right.
    Index tips meet at top, thumb tips meet at bottom.
    """
    scale = 1.0

    # Left Hand (reaches rightward towards center)
    l_wrist = (420, 520, 0.0)
    l_thumb_cmc = (460, 490, 0.0)
    l_thumb_mcp = (510, 480, 0.0)
    l_thumb_ip = (565, 475, 0.0)
    l_thumb_tip = (620, 470, 0.0)  # Bottom of heart

    l_index_mcp = (460, 410, 0.0)
    l_index_pip = (500, 370, 0.0)
    l_index_dip = (555, 360, 0.0)
    l_index_tip = (620, 370, 0.0)  # Top of heart

    # Curled remaining fingers
    l_mid = [(450, 410, 0.0), (470, 440, 0.0), (460, 460, 0.0), (450, 450, 0.0)]
    l_ring = [(440, 420, 0.0), (460, 450, 0.0), (450, 470, 0.0), (440, 460, 0.0)]
    l_pinky = [(430, 430, 0.0), (445, 460, 0.0), (440, 480, 0.0), (430, 470, 0.0)]

    l_lms = [
        l_wrist,
        l_thumb_cmc, l_thumb_mcp, l_thumb_ip, l_thumb_tip,
        l_index_mcp, l_index_pip, l_index_dip, l_index_tip,
        l_mid[0], l_mid[1], l_mid[2], l_mid[3],
        l_ring[0], l_ring[1], l_ring[2], l_ring[3],
        l_pinky[0], l_pinky[1], l_pinky[2], l_pinky[3]
    ]

    # Right Hand (reaches leftward towards center)
    r_wrist = (860, 520, 0.0)
    r_thumb_cmc = (820, 490, 0.0)
    r_thumb_mcp = (770, 480, 0.0)
    r_thumb_ip = (715, 475, 0.0)
    r_thumb_tip = (640, 470, 0.0)  # Bottom of heart (touches left thumb at 620-640)

    r_index_mcp = (820, 410, 0.0)
    r_index_pip = (780, 370, 0.0)
    r_index_dip = (725, 360, 0.0)
    r_index_tip = (640, 370, 0.0)  # Top of heart (touches left index at 620-640)

    r_mid = [(830, 410, 0.0), (810, 440, 0.0), (820, 460, 0.0), (830, 450, 0.0)]
    r_ring = [(840, 420, 0.0), (820, 450, 0.0), (830, 470, 0.0), (840, 460, 0.0)]
    r_pinky = [(850, 430, 0.0), (835, 460, 0.0), (840, 480, 0.0), (850, 470, 0.0)]

    r_lms = [
        r_wrist,
        r_thumb_cmc, r_thumb_mcp, r_thumb_ip, r_thumb_tip,
        r_index_mcp, r_index_pip, r_index_dip, r_index_tip,
        r_mid[0], r_mid[1], r_mid[2], r_mid[3],
        r_ring[0], r_ring[1], r_ring[2], r_ring[3],
        r_pinky[0], r_pinky[1], r_pinky[2], r_pinky[3]
    ]

    left_dict = {
        "landmarks": l_lms,
        "handedness": "Left",
        "score": 0.99,
        "bbox": (410, 350, 240, 190),
        "center": (520, 440),
    }

    right_dict = {
        "landmarks": r_lms,
        "handedness": "Right",
        "score": 0.99,
        "bbox": (630, 350, 240, 190),
        "center": (740, 440),
    }

    return left_dict, right_dict


def run_comprehensive_tests():
    """Run all 8 required test scenarios."""
    print("=" * 65)
    print("  HAND TRACKING, FINGER COUNTING & LOVE GESTURE TEST SUITE")
    print("=" * 65)

    counter = FingerCounter(smooth_history=1)
    detector = HandDetector(mode="image", max_hands=2)

    # -------------------------------------------------------------
    # Scenario 7: No hand visible -> Display 0
    # -------------------------------------------------------------
    print("\n[Scenario 7] Testing No Hand Visible...")
    res = counter.count_all_hands([], apply_smoothing=False)
    assert res["num_hands"] == 0
    assert res["total_fingers"] == 0
    assert not res["love_detected"]
    assert res["gesture_status"] == "No Hands Detected"
    print("  ✓ Correctly handled 0 hands: total_fingers=0, status='No Hands Detected'.")

    # -------------------------------------------------------------
    # Scenario 5: Closed Fist -> Count 0
    # -------------------------------------------------------------
    print("\n[Scenario 5] Testing Closed Fist (all fingers folded)...")
    fist_hand = create_synthetic_hand_landmarks("Right", [False, False, False, False, False])
    fist_res = counter.count_all_hands([fist_hand], apply_smoothing=False)
    assert fist_res["total_fingers"] == 0, f"Expected 0, got {fist_res['total_fingers']}"
    print("  ✓ Closed fist accurately counted as 0 fingers.")

    # -------------------------------------------------------------
    # Scenario 6: Open Palm -> Count 5
    # -------------------------------------------------------------
    print("\n[Scenario 6] Testing Open Palm (all 5 fingers extended)...")
    palm_hand = create_synthetic_hand_landmarks("Right", [True, True, True, True, True])
    palm_res = counter.count_all_hands([palm_hand], apply_smoothing=False)
    assert palm_res["total_fingers"] == 5, f"Expected 5, got {palm_res['total_fingers']}"
    print("  ✓ Open palm accurately counted as 5 fingers.")

    # -------------------------------------------------------------
    # Scenario 3: One hand showing 3 raised fingers -> Count 3
    # -------------------------------------------------------------
    print("\n[Scenario 3] Testing One Hand with 3 raised fingers...")
    three_hand = create_synthetic_hand_landmarks("Right", [False, True, True, True, False])
    three_res = counter.count_all_hands([three_hand], apply_smoothing=False)
    assert three_res["total_fingers"] == 3, f"Expected 3, got {three_res['total_fingers']}"
    print("  ✓ One hand with 3 fingers counted accurately as 3.")

    # -------------------------------------------------------------
    # Scenario 4: One hand with 2 raised and 3 folded fingers -> Count 2
    # -------------------------------------------------------------
    print("\n[Scenario 4] Testing 2 raised and 3 folded fingers (Peace Sign)...")
    peace_hand = create_synthetic_hand_landmarks("Right", [False, True, True, False, False])
    peace_res = counter.count_all_hands([peace_hand], apply_smoothing=False)
    assert peace_res["total_fingers"] == 2, f"Expected 2, got {peace_res['total_fingers']}"
    print("  ✓ Peace sign (2 raised, 3 folded) counted accurately as 2.")

    # -------------------------------------------------------------
    # Folded / Bent Finger Strictness Test
    # -------------------------------------------------------------
    print("\n[Strictness Check] Verifying bent / folded fingers are never counted...")
    # Create hand where Middle finger is halfway bent (PIP joint angle ~ 90 deg)
    bent_hand = create_synthetic_hand_landmarks("Right", [False, True, False, False, False])
    # Deliberately modify middle finger tip to be partially bent
    mcp_y = bent_hand["landmarks"][9][1]
    bent_hand["landmarks"][10] = (bent_hand["landmarks"][9][0], mcp_y - 25, 0.0) # PIP
    bent_hand["landmarks"][11] = (bent_hand["landmarks"][9][0] + 20, mcp_y - 15, 0.0) # DIP bent
    bent_hand["landmarks"][12] = (bent_hand["landmarks"][9][0] + 25, mcp_y + 10, 0.0) # TIP curled
    bent_res = counter.count_hand_fingers(bent_hand, apply_smoothing=False)
    assert not bent_res["fingers"][2], "Bent middle finger was incorrectly counted as raised!"
    assert bent_res["total"] == 1, f"Expected only index finger raised (1), got {bent_res['total']}"
    print("  ✓ Strictly verified: Bent and curled fingers evaluate to 0.")

    # -------------------------------------------------------------
    # Scenario 2: Both hands visible, not forming a heart -> Normal counting
    # -------------------------------------------------------------
    print("\n[Scenario 2] Testing Both Hands Visible, Normal Counting...")
    h_left = create_synthetic_hand_landmarks("Left", [False, True, True, True, False], origin_x=280)  # 3 fingers
    h_right = create_synthetic_hand_landmarks("Right", [True, True, True, True, True], origin_x=960) # 5 fingers
    two_hand_res = counter.count_all_hands([h_left, h_right], apply_smoothing=False)
    assert two_hand_res["num_hands"] == 2
    assert not two_hand_res["love_detected"]
    assert two_hand_res["left_count"] == 3
    assert two_hand_res["right_count"] == 5
    assert two_hand_res["total_fingers"] == 8
    assert two_hand_res["gesture_status"] == "Counting Fingers"
    print("  ✓ Both hands normal mode: Left=3, Right=5, Total=8, no false LOVE trigger.")

    # -------------------------------------------------------------
    # Scenario 1: Both hands forming a heart shape -> Display LOVE ❤️
    # -------------------------------------------------------------
    print("\n[Scenario 1] Testing Two-Hand Love/Heart Gesture Recognition...")
    hl_heart, hr_heart = create_two_hand_heart_landmarks()
    # Feed heart gesture over 3 frames to satisfy temporal hysteresis
    for _ in range(4):
        heart_res = counter.count_all_hands([hl_heart, hr_heart], apply_smoothing=False)

    assert heart_res["num_hands"] == 2
    assert heart_res["love_detected"], f"Heart shape was not recognized! Details: {heart_res}"
    assert "Love Gesture Detected" in heart_res["gesture_status"]
    print(f"  ✓ Love gesture detected successfully! Status: '{heart_res['gesture_status']}'.")
    print(f"  ✓ Heart center detected at {heart_res['love_center']}, confidence: {heart_res['love_confidence']}")

    # -------------------------------------------------------------
    # Scenario 8: Break the heart shape -> Resume normal counting
    # -------------------------------------------------------------
    print("\n[Scenario 8] Breaking Heart Shape and Resuming Normal Counting...")
    # Separate hands so heart breaks
    hl_apart = create_synthetic_hand_landmarks("Left", [False, True, True, False, False], origin_x=250)  # 2 fingers
    hr_apart = create_synthetic_hand_landmarks("Right", [False, True, False, False, False], origin_x=980) # 1 finger
    for _ in range(5):
        broken_res = counter.count_all_hands([hl_apart, hr_apart], apply_smoothing=False)

    assert not broken_res["love_detected"], "LOVE message persisted after heart was broken!"
    assert broken_res["gesture_status"] == "Counting Fingers"
    assert broken_res["left_count"] == 2
    assert broken_res["right_count"] == 1
    assert broken_res["total_fingers"] == 3
    print("  ✓ Heart shape broken: LOVE message removed, resumed normal count (2 + 1 = 3).")

    # -------------------------------------------------------------
    # Test Dashboard Visual Rendering with Love Gesture Heart
    # -------------------------------------------------------------
    print("\n[Visual Rendering] Testing Heart Animation & HUD Rendering...")
    test_img = np.full((720, 1280, 3), (20, 24, 32), dtype=np.uint8)

    # Re-trigger heart state for demo image
    for _ in range(4):
        demo_res = counter.count_all_hands([hl_heart, hr_heart], apply_smoothing=False)

    detector.draw_hand_visuals(test_img, hl_heart, draw_box=True, draw_skeleton=True)
    detector.draw_hand_visuals(test_img, hr_heart, draw_box=True, draw_skeleton=True)
    detector.draw_love_heart_effect(test_img, center=demo_res["love_center"], size=demo_res["love_size"], anim_time=1.5)

    from main import HandTrackingApp
    app = HandTrackingApp(width=1280, height=720)
    dashboard_img = app.draw_dashboard(test_img, demo_res, fps=30.0)

    assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    demo_heart_path = os.path.join(assets_dir, "demo_love_gesture.png")
    cv2.imwrite(demo_heart_path, dashboard_img)
    print(f"  ✓ Love gesture dashboard rendered. Screenshot saved to {demo_heart_path}")

    detector.close()
    print("\n" + "=" * 65)
    print("  ALL 8 TEST SCENARIOS PASSED WITH 100% ACCURACY!")
    print("=" * 65)


if __name__ == "__main__":
    run_comprehensive_tests()
