# Real-Time Hand Tracking, Strict Finger Counting & Love Gesture Recognition

A high-performance, real-time Computer Vision application built using **Python 3**, **OpenCV**, **MediaPipe**, and **NumPy**. This application captures video from the webcam, detects and tracks up to two hands simultaneously with 21 3D landmarks each, strictly counts raised fingers (0 to 5 per hand, 0 to 10 total), recognizes the **Two-Hand Love/Heart Gesture ❤️**, and renders a real-time HUD dashboard.

---

## 📸 Dashboard Previews

| Strict Finger Counting Dashboard | Two-Hand Love Gesture Recognition ❤️ |
|:---:|:---:|
| ![Finger Counting Dashboard](assets/demo_dashboard.png) | ![Love Gesture Dashboard](assets/demo_love_gesture.png) |

---

## 🌟 Upgraded Intelligent Features

1. **Two-Hand Love Gesture Recognition ❤️**:
   - Detects both hands simultaneously when brought together into a heart shape.
   - Tracks relative proximity of index fingertips (top of heart) and thumb tips (bottom apex of heart).
   - Validates vertical ordering, cavity enclosure, and finger curvature with geometric landmark analysis.
   - Triggers a pulsing procedural neon heart animation and prominent `LOVE ❤️` notification banner.
   - Employs temporal hysteresis: stays active while the heart is held, and removes the message instantly when broken.

2. **Strict & Accurate Finger Counting**:
   - Counts **only** fingers that are genuinely raised and extended.
   - A folded or bent finger is **always evaluated as 0**. Partially folded fingers are rejected.
   - Multi-criteria validation:
     - Joint collinearity angles ($\cos \theta$ across MCP, PIP, DIP, TIP).
     - Radial distance ratios from knuckle MCP ($\text{dist}(\text{TIP}, \text{MCP}) > 1.35 \times \text{dist}(\text{PIP}, \text{MCP})$).
     - Radial distance ratios from Wrist ($\text{dist}(\text{TIP}, \text{Wrist}) > 1.12 \times \text{dist}(\text{PIP}, \text{Wrist})$).
     - Upright height hierarchy ($P_{\text{tip}}.y < P_{\text{dip}}.y < P_{\text{pip}}.y$).
   - Rotation-invariant and perspective-robust for both Left and Right hands.

3. **Smart Gesture Priority**:
   - Priority 1: Check if both hands form a Love/Heart gesture $\to$ display `LOVE ❤️` prominently.
   - Priority 2: Standard individual and total finger counting.
   - Seamless, flicker-free transitions between modes.

4. **Dual Interface**:
   - **Desktop App (`main.py`)**: High-performance native OpenCV window with glassmorphic HUD.
   - **Web Dashboard (`app_web.py`)**: Browser-accessible web app running on `http://localhost:5000` with live MJPEG stream and interactive telemetry.

---

## 📁 Project Structure

```text
hand-detection-project/
│
├── main.py              # Application entry point & native OpenCV HUD dashboard
├── app_web.py           # Web streaming dashboard (http://localhost:5000)
├── hand_detector.py     # MediaPipe hand detection, 21-landmark tracking & glowing heart animation
├── finger_counter.py    # Strict finger angle/distance analysis & Love gesture recognition
├── test_pipeline.py     # Automated 8-scenario verification test suite
├── requirements.txt     # Python library dependencies
├── README.md            # In-depth architectural and mathematical documentation
└── assets/
    ├── hand_landmarker.task   # Official Google MediaPipe HandLandmarker model bundle
    ├── demo_dashboard.png     # Finger counting screenshot
    └── demo_love_gesture.png  # Love gesture recognition screenshot
```

---

## ⚙️ Installation & Setup

### 1. Install Dependencies
Open **Windows PowerShell** and navigate to the project directory:

```powershell
cd "d:\Project\Detection and Tracking"
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Option A: Web Dashboard (Interactive Browser Link)
```powershell
python app_web.py
```
Then open in your browser:
👉 **[http://localhost:5000](http://localhost:5000)** or **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

### Option B: Native Desktop Window
```powershell
python main.py
```

### Command-Line Arguments:
```powershell
# Specify camera index (e.g., external webcam at index 1)
python main.py --camera-id 1

# Change window resolution
python main.py --width 1280 --height 720

# Run automated 8-scenario test suite
python main.py --test
```

---

## 🎮 Controls & Keybindings

| Key | Action |
|:---:|:---|
| **`Q`** or **`q`** or **`ESC`** | Cleanly exit application and release webcam |
| **`R`** or **`r`** | Reset detection & temporal smoothing buffers |
| **`H`** or **`h`** | Toggle HUD Dashboard overlay on / off |

---

## 🧪 8-Scenario Verification Results

Executed via `python test_pipeline.py`:
- **Scenario 1**: Both hands forming a heart shape $\to$ **Display LOVE ❤️** [PASSED]
- **Scenario 2**: Both hands visible, normal mode (3 + 5 = 8) $\to$ **Counting Fingers** [PASSED]
- **Scenario 3**: One hand showing 3 raised fingers $\to$ **Count 3** [PASSED]
- **Scenario 4**: One hand with 2 raised and 3 folded (Peace Sign) $\to$ **Count 2** [PASSED]
- **Scenario 5**: Closed fist $\to$ **Count 0** [PASSED]
- **Scenario 6**: Open palm $\to$ **Count 5** [PASSED]
- **Scenario 7**: No hand visible $\to$ **Display 0, Status: No Hands Detected** [PASSED]
- **Scenario 8**: Break heart shape $\to$ **Remove LOVE message & resume normal counting** [PASSED]
- **Strictness Check**: Partially folded / bent fingers $\to$ **Strictly evaluated as 0** [PASSED]
