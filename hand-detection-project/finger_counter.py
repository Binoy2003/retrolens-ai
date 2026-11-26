"""
Finger Counter & Gesture Recognition Module.
Features:
- Strict geometric finger extension analysis (eliminates false counts for folded/bent fingers)
- Two-Hand Love / Heart Gesture Recognition using inter-hand landmark geometry
- Smart Gesture Priority (Love Gesture overrides finger count with seamless transition)
- Temporal hysteresis stabilization
"""

import math
from typing import List, Dict, Any, Tuple, Optional
from collections import deque


class FingerCounter:
    """
    Intelligent Finger Counter and Multi-Hand Gesture Recognizer.
    - Accurately counts 0 to 5 fingers per hand (only fully extended fingers).
    - Detects Two-Hand Love/Heart Gesture formed by index fingers and thumbs.
    - Applies smart gesture priority and temporal smoothing.
    """

    # Landmark indices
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

    FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    TIP_IDS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

    def __init__(self, smooth_history: int = 4):
        """
        Initialize the FingerCounter and Gesture Recognizer.

        Args:
            smooth_history: Frame count for vote-based stabilization.
        """
        self.smooth_history = max(1, smooth_history)
        # Separate history buffers for Left and Right hands
        self.history = {
            "Left": deque(maxlen=self.smooth_history),
            "Right": deque(maxlen=self.smooth_history),
        }
        # Hysteresis buffer for Two-Hand Love Gesture
        self.love_history = deque(maxlen=6)
        self.is_love_active = False

    @staticmethod
    def _dist(p1: Tuple[float, ...], p2: Tuple[float, ...]) -> float:
        """Calculate 2D Euclidean distance between two points."""
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    @staticmethod
    def _dist_3d(p1: Tuple[float, ...], p2: Tuple[float, ...]) -> float:
        """Calculate 3D Euclidean distance between two points."""
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        dz = (p1[2] - p2[2]) if len(p1) > 2 and len(p2) > 2 else 0.0
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @staticmethod
    def _vector_cos(
        a: Tuple[float, ...], b: Tuple[float, ...], c: Tuple[float, ...]
    ) -> float:
        """
        Compute cosine of angle formed by vectors (b - a) and (c - b).
        Values close to 1.0 indicate straight alignment; values <= 0.0 indicate folded.
        """
        v1 = (b[0] - a[0], b[1] - a[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.hypot(v1[0], v1[1])
        mag2 = math.hypot(v2[0], v2[1])
        if mag1 < 1e-5 or mag2 < 1e-5:
            return 0.0
        return dot / (mag1 * mag2)

    def is_thumb_raised(self, lms: List[Tuple[float, ...]], handedness: str) -> bool:
        """
        Strictly determine if the thumb is extended/raised.
        A thumb curled into a fist or folded against index/palm must be FALSE.
        """
        p0 = lms[self.WRIST]
        p1 = lms[self.THUMB_CMC]
        p2 = lms[self.THUMB_MCP]
        p3 = lms[self.THUMB_IP]
        p4 = lms[self.THUMB_TIP]
        p5 = lms[self.INDEX_MCP]
        p17 = lms[self.PINKY_MCP]

        # 1. Thumb joint straightness (MCP -> IP -> TIP)
        cos_thumb = self._vector_cos(p2, p3, p4)
        dist_tip_cmc = self._dist(p4, p1)
        dist_ip_cmc = self._dist(p3, p1)
        is_straight = (dist_tip_cmc > dist_ip_cmc * 1.12) and (cos_thumb > 0.50)

        # 2. Distance from Thumb Tip to Pinky MCP (17) vs Thumb IP to Pinky MCP
        dist_tip_pinky = self._dist(p4, p17)
        dist_ip_pinky = self._dist(p3, p17)
        dist_mcp_pinky = self._dist(p2, p17)

        # 3. Distance from Thumb Tip to Index MCP (5)
        dist_tip_index = self._dist(p4, p5)
        dist_ip_index = self._dist(p3, p5)

        # 4. Check for standard thumbs-up (upright vertical thumb)
        is_thumbs_up = (
            p4[1] < p3[1] - 8
            and p3[1] < p2[1]
            and dist_tip_cmc > dist_ip_cmc * 1.15
            and self._dist(p4, p0) > self._dist(p3, p0) * 1.15
            and dist_tip_index > dist_ip_index * 1.05
        )
        if is_thumbs_up:
            return True

        # 5. Handedness-specific lateral check in mirrored view
        # When facing camera with palm forward:
        # - Mirrored Right Hand: Thumb points left (smaller x)
        # - Mirrored Left Hand: Thumb points right (larger x)
        hand_lower = handedness.lower()
        if hand_lower == "right":
            lateral_extended = (p4[0] < p3[0] - 5) and (p4[0] < p2[0] - 8)
        else:
            lateral_extended = (p4[0] > p3[0] + 5) and (p4[0] > p2[0] + 8)

        # Must be abducted outward away from pinky base
        outward_abduction = (
            dist_tip_pinky > dist_ip_pinky * 1.12
            and dist_tip_pinky > dist_mcp_pinky * 1.05
        )

        # Must not be curled against index finger or into palm
        not_curled = (
            dist_tip_index > dist_ip_index * 1.08
            and dist_tip_pinky > dist_ip_pinky * 1.05
        )

        if outward_abduction and lateral_extended and is_straight and not_curled:
            return True

        return False

    def is_finger_raised(
        self,
        lms: List[Tuple[float, ...]],
        tip_idx: int,
        dip_idx: int,
        pip_idx: int,
        mcp_idx: int,
    ) -> bool:
        """
        Strictly determine if an individual finger (Index, Middle, Ring, Pinky) is extended.
        If a finger is folded or bent, it MUST return False.
        """
        p_wrist = lms[self.WRIST]
        p_mcp = lms[mcp_idx]
        p_pip = lms[pip_idx]
        p_dip = lms[dip_idx]
        p_tip = lms[tip_idx]

        # 1. Joint angle collinearity
        # Angle at PIP (MCP -> PIP -> DIP)
        cos_pip = self._vector_cos(p_mcp, p_pip, p_dip)
        # Angle at DIP (PIP -> DIP -> TIP)
        cos_dip = self._vector_cos(p_pip, p_dip, p_tip)
        # Total finger line (MCP -> TIP vs MCP -> PIP)
        v_base = (p_pip[0] - p_mcp[0], p_pip[1] - p_mcp[1])
        v_tip = (p_tip[0] - p_mcp[0], p_tip[1] - p_mcp[1])
        dot = v_base[0] * v_tip[0] + v_base[1] * v_tip[1]
        mag1 = math.hypot(v_base[0], v_base[1])
        mag2 = math.hypot(v_tip[0], v_tip[1])
        cos_total = (dot / (mag1 * mag2)) if (mag1 > 1e-5 and mag2 > 1e-5) else 0.0

        # Straightness requirement: both joints must not be sharply bent
        straight_check = (cos_pip > 0.55) and (cos_dip > 0.40) and (cos_total > 0.65)

        # 2. Radial distance from MCP Knuckle
        # When extended, TIP is much further from MCP than PIP is
        dist_tip_mcp = self._dist(p_tip, p_mcp)
        dist_pip_mcp = self._dist(p_pip, p_mcp)
        dist_mcp_check = dist_tip_mcp > dist_pip_mcp * 1.35

        # 3. Distance from Wrist
        dist_tip_wrist = self._dist(p_tip, p_wrist)
        dist_pip_wrist = self._dist(p_pip, p_wrist)
        dist_wrist_check = dist_tip_wrist > dist_pip_wrist * 1.12

        # 4. Upright check when hand is primarily vertical (wrist below MCP)
        wrist_below_palm = p_wrist[1] > p_mcp[1] - 15
        if wrist_below_palm:
            # Tip must strictly be higher than DIP and PIP
            upright_check = (p_tip[1] < p_dip[1] - 4) and (p_tip[1] < p_pip[1] - 10)
            return upright_check and dist_wrist_check and dist_mcp_check and straight_check
        else:
            # Tilted or sideways hand: rely strictly on joint collinearity and distance
            return dist_wrist_check and dist_mcp_check and straight_check

    def count_hand_fingers(
        self, hand_info: Dict[str, Any], apply_smoothing: bool = True
    ) -> Dict[str, Any]:
        """
        Count raised fingers for a single detected hand.

        Args:
            hand_info: Hand dictionary from HandDetector.
            apply_smoothing: Whether to apply temporal smoothing across frames.

        Returns:
            Dictionary with finger counting details.
        """
        lms = hand_info["landmarks"]
        handedness = hand_info.get("handedness", "Right")

        # 1. Thumb
        thumb = self.is_thumb_raised(lms, handedness)

        # 2. Index
        index = self.is_finger_raised(
            lms, self.INDEX_TIP, self.INDEX_DIP, self.INDEX_PIP, self.INDEX_MCP
        )

        # 3. Middle
        middle = self.is_finger_raised(
            lms, self.MIDDLE_TIP, self.MIDDLE_DIP, self.MIDDLE_PIP, self.MIDDLE_MCP
        )

        # 4. Ring
        ring = self.is_finger_raised(
            lms, self.RING_TIP, self.RING_DIP, self.RING_PIP, self.RING_MCP
        )

        # 5. Pinky
        pinky = self.is_finger_raised(
            lms, self.PINKY_TIP, self.PINKY_DIP, self.PINKY_PIP, self.PINKY_MCP
        )

        raw_fingers = [thumb, index, middle, ring, pinky]

        # Temporal smoothing to prevent 1-frame flickering
        if apply_smoothing:
            buf = self.history.get(handedness)
            if buf is not None:
                buf.append(raw_fingers)
                # Majority vote for each finger across buffer
                smoothed_fingers = []
                for finger_idx in range(5):
                    votes = sum(1 for f_list in buf if f_list[finger_idx])
                    smoothed_fingers.append(votes >= (len(buf) / 2.0))
                fingers = smoothed_fingers
            else:
                fingers = raw_fingers
        else:
            fingers = raw_fingers

        total = sum(1 for f in fingers if f)
        raised_names = [self.FINGER_NAMES[i] for i, f in enumerate(fingers) if f]
        raised_indices = [self.TIP_IDS[i] for i, f in enumerate(fingers) if f]

        return {
            "handedness": handedness,
            "total": total,
            "fingers": fingers,
            "finger_names": self.FINGER_NAMES,
            "raised_names": raised_names,
            "raised_indices": raised_indices,
            "score": hand_info.get("score", 1.0),
        }

    def detect_love_gesture(
        self, hands_list: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Recognize Two-Hand Love/Heart Gesture formed by both hands.
        Geometric principles:
        1. Both hands are present and positioned close to each other.
        2. Index fingertips touch or are very close at the top of the heart.
        3. Thumb tips touch or are very close at the bottom apex of the heart.
        4. Index tips are vertically higher (smaller y) than thumb tips.
        5. Hand palms are separated laterally, forming an enclosed heart contour.

        Returns:
            Dictionary with:
                - 'is_love': bool
                - 'confidence': float (0.0 to 1.0)
                - 'center': (cx, cy) center of the heart
                - 'top_pt': (x, y) apex between index fingertips
                - 'bottom_pt': (x, y) apex between thumb tips
                - 'size': float estimated heart diameter
        """
        if len(hands_list) < 2:
            self.love_history.append(False)
            self.is_love_active = False
            return {
                "is_love": False,
                "confidence": 0.0,
                "center": (0, 0),
                "top_pt": (0, 0),
                "bottom_pt": (0, 0),
                "size": 0.0,
            }

        # Order hands left-to-right based on x-coordinate of wrist/palm center
        h1, h2 = hands_list[0], hands_list[1]
        c1_x = h1["landmarks"][self.WRIST][0]
        c2_x = h2["landmarks"][self.WRIST][0]

        left_hand = h1 if c1_x < c2_x else h2
        right_hand = h2 if c1_x < c2_x else h1

        l_lms = left_hand["landmarks"]
        r_lms = right_hand["landmarks"]

        # Landmark references
        l_index_tip = l_lms[self.INDEX_TIP]
        r_index_tip = r_lms[self.INDEX_TIP]
        l_thumb_tip = l_lms[self.THUMB_TIP]
        r_thumb_tip = r_lms[self.THUMB_TIP]

        l_wrist = l_lms[self.WRIST]
        r_wrist = r_lms[self.WRIST]
        l_mid_mcp = l_lms[self.MIDDLE_MCP]
        r_mid_mcp = r_lms[self.MIDDLE_MCP]

        # Calculate characteristic scale of the hands (wrist to middle MCP)
        scale_l = max(30.0, self._dist(l_wrist, l_mid_mcp))
        scale_r = max(30.0, self._dist(r_wrist, r_mid_mcp))
        hand_scale = (scale_l + scale_r) / 2.0

        # 1. Proximity of Index Fingertips (top of heart)
        dist_index_tips = self._dist(l_index_tip, r_index_tip)
        norm_dist_index = dist_index_tips / hand_scale

        # 2. Proximity of Thumb Tips (bottom of heart)
        dist_thumb_tips = self._dist(l_thumb_tip, r_thumb_tip)
        norm_dist_thumb = dist_thumb_tips / hand_scale

        # 3. Vertical alignment (Index tips MUST be above Thumb tips)
        y_index_mid = (l_index_tip[1] + r_index_tip[1]) / 2.0
        y_thumb_mid = (l_thumb_tip[1] + r_thumb_tip[1]) / 2.0
        vertical_span = y_thumb_mid - y_index_mid  # Positive when index is higher than thumbs

        # 4. Lateral separation of wrists/palms (hands must form an enclosed cavity)
        wrist_dist = self._dist(l_wrist, r_wrist)
        norm_wrist_dist = wrist_dist / hand_scale

        # 5. Index fingers curvature/orientation
        # Left index reaches rightward: tip_x >= mcp_x - 15
        # Right index reaches leftward: tip_x <= mcp_x + 15
        l_idx_reaches_center = l_index_tip[0] > l_lms[self.INDEX_MCP][0] - 25
        r_idx_reaches_center = r_index_tip[0] < r_lms[self.INDEX_MCP][0] + 25

        # Check thresholds
        index_tips_close = norm_dist_index < 0.85
        thumb_tips_close = norm_dist_thumb < 0.85
        vertical_order_valid = vertical_span > (0.22 * hand_scale)
        palms_separated = norm_wrist_dist > 0.80

        raw_match = (
            index_tips_close
            and thumb_tips_close
            and vertical_order_valid
            and palms_separated
            and l_idx_reaches_center
            and r_idx_reaches_center
        )

        # Compute confidence score
        s1 = max(0.0, 1.0 - (norm_dist_index / 0.85))
        s2 = max(0.0, 1.0 - (norm_dist_thumb / 0.85))
        s3 = min(1.0, max(0.0, vertical_span / (0.8 * hand_scale)))
        confidence = (0.4 * s1 + 0.4 * s2 + 0.2 * s3) if raw_match else 0.0

        # Temporal Hysteresis stabilization
        self.love_history.append(raw_match)
        positive_votes = sum(1 for v in self.love_history if v)

        if not self.is_love_active:
            # Require at least 3 positive frames to activate
            if positive_votes >= 3:
                self.is_love_active = True
        else:
            # Once active, only deactivate if positive frames drop below 2
            if positive_votes < 2:
                self.is_love_active = False

        # Calculate geometric center of the heart
        cx = int((l_index_tip[0] + r_index_tip[0] + l_thumb_tip[0] + r_thumb_tip[0]) / 4.0)
        cy = int((l_index_tip[1] + r_index_tip[1] + l_thumb_tip[1] + r_thumb_tip[1]) / 4.0)
        top_x = int((l_index_tip[0] + r_index_tip[0]) / 2.0)
        top_y = int(y_index_mid)
        bot_x = int((l_thumb_tip[0] + r_thumb_tip[0]) / 2.0)
        bot_y = int(y_thumb_mid)

        return {
            "is_love": self.is_love_active,
            "confidence": round(confidence, 2),
            "center": (cx, cy),
            "top_pt": (top_x, top_y),
            "bottom_pt": (bot_x, bot_y),
            "size": float(hand_scale * 1.5),
        }

    def count_all_hands(
        self, hands_list: List[Dict[str, Any]], apply_smoothing: bool = True
    ) -> Dict[str, Any]:
        """
        Aggregate finger counting across all detected hands with Smart Gesture Priority.

        Priority Rules:
        1. Check whether both hands form a Love/Heart gesture.
        2. If Love gesture is detected, set gesture_status = 'Love Gesture Detected! ❤️'
           and love_detected = True.
        3. Otherwise, perform standard finger counting.
        4. Independent hand metrics are always computed for dashboard inspection.

        Args:
            hands_list: List of hands detected in current frame.
            apply_smoothing: Whether to stabilize counts.

        Returns:
            Dictionary containing aggregated metrics, love gesture state, and details.
        """
        hands_details = []
        left_count = 0
        right_count = 0
        active_handedness = set()

        for hand_info in hands_list:
            res = self.count_hand_fingers(hand_info, apply_smoothing=apply_smoothing)
            hands_details.append(res)
            handedness = res["handedness"]
            active_handedness.add(handedness)
            if handedness.lower() == "left":
                left_count = res["total"]
            else:
                right_count = res["total"]

        # Decay history for hands not present in this frame
        for h in ["Left", "Right"]:
            if h not in active_handedness and len(self.history[h]) > 0:
                self.history[h].clear()

        # Step 1: Check Two-Hand Love Gesture
        love_res = self.detect_love_gesture(hands_list)
        is_love = love_res["is_love"]

        # Step 2: Smart Gesture Priority
        if is_love:
            gesture_status = "Love Gesture Detected! ❤️"
            # When forming love gesture, display LOVE prominently
            total_fingers = sum(h["total"] for h in hands_details)
        elif len(hands_details) > 0:
            gesture_status = "Counting Fingers"
            total_fingers = sum(h["total"] for h in hands_details)
        else:
            gesture_status = "No Hands Detected"
            total_fingers = 0

        return {
            "num_hands": len(hands_details),
            "left_count": left_count if any(h["handedness"].lower() == "left" for h in hands_details) else 0,
            "right_count": right_count if any(h["handedness"].lower() == "right" for h in hands_details) else 0,
            "has_left": any(h["handedness"].lower() == "left" for h in hands_details),
            "has_right": any(h["handedness"].lower() == "right" for h in hands_details),
            "total_fingers": total_fingers,
            "hands_details": hands_details,
            # Love Gesture Metadata
            "love_detected": is_love,
            "love_confidence": love_res["confidence"],
            "love_center": love_res["center"],
            "love_top_pt": love_res["top_pt"],
            "love_bottom_pt": love_res["bottom_pt"],
            "love_size": love_res["size"],
            "gesture_status": gesture_status,
        }

    def reset(self):
        """Reset temporal smoothing buffers and love gesture history."""
        self.history["Left"].clear()
        self.history["Right"].clear()
        self.love_history.clear()
        self.is_love_active = False
