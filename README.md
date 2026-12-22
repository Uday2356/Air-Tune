# AirTune

**AirTune** is a real-time hand gesture control system that uses computer vision to control system volume and screen brightness through intuitive pinch gestures. Built with MediaPipe's HandLandmarker for accurate hand tracking and landmark detection.

## 🎯 Purpose

AirTune enables hands-free control of your computer's audio volume and display brightness using simple hand gestures captured via webcam. It's designed as a local desktop application demonstrating real-time computer vision and system integration.

## ✨ Main Features

- **Dual-Hand Gesture Control**: 
  - **Left Hand** (Pinch gesture): Controls system volume (0-100%)
  - **Right Hand** (Pinch gesture): Controls screen brightness (0-100%)

- **Real-time Hand Tracking**: Uses MediaPipe Tasks HandLandmarker for robust 21-landmark hand detection
- **Visual Feedback**: Live webcam feed with landmark overlay, connection skeleton, handedness labels, and pinch distance visualization
- **Smooth Control**: Exponential smoothing and dead-zone filtering for stable, responsive control
- **On-Screen UI**: Vertical progress bars showing current volume/brightness levels with detection status

## 🛠 Technologies & Libraries

| Library | Purpose |
|---------|---------|
| **MediaPipe** (0.10+) | Hand landmark detection via HandLandmarker task |
| **OpenCV** (4.8+) | Video capture, image processing, UI drawing |
| **NumPy** (1.24+) | Numerical computations (distance calculations, interpolation) |
| **pycaw** (Windows only) | Windows Core Audio API for system volume control |
| **screen-brightness-control** (Windows only) | Cross-display brightness control |
| **Streamlit** (1.28+) | Web deployment framework (for cloud demo) |

### Model Asset
- `hand_landmarker.task` — MediaPipe's pre-trained hand landmarker model (included in repository)

## 📦 Installation

### Local Development (Windows)

```bash
# Clone the repository
git clone https://github.com/your-username/AirTune.git
cd AirTune

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Linux/macOS (Core Tracking Only)

```bash
# Install system dependencies
sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies (pycaw/sbc not available)
pip install mediapipe opencv-python numpy streamlit
```

## ▶️ Execution

### Run Hand Tracker (Visualization Only)
```bash
python hand_tracker.py              # Webcam mode
python hand_tracker.py image.jpg    # Single image mode
python hand_tracker.py image.jpg output.jpg  # Save annotated image
```

### Run Gesture Control (Volume + Brightness)
```bash
python gesture_control.py
```

**Controls:**
- `q` — Quit application
- `s` — Save screenshot (in hand_tracker.py)

## ☁️ Deployment on Streamlit Community Cloud

### ⚠️ Important Limitations

**AirTune's hardware control features (volume/brightness) will NOT work on Streamlit Community Cloud.**

| Feature | Local Windows | Streamlit Cloud |
|---------|---------------|-----------------|
| Hand tracking & visualization | ✅ Works | ✅ Works |
| System volume control (pycaw) | ✅ Works | ❌ **No access to host audio** |
| Screen brightness control | ✅ Works | ❌ **No access to host display** |
| Webcam access | ✅ Local camera | ⚠️ **Requires user permission; runs on server** |

### Why Hardware Control Fails on Cloud

1. **pycaw** requires Windows Core Audio APIs — only available on Windows host
2. **screen-brightness-control** requires direct display hardware access — not available in Linux containers
3. Streamlit Cloud runs in **remote Linux containers** — cannot control the end user's local computer hardware
4. Webcam access on cloud goes to the **server**, not the viewer's browser

### Deploying a Visualization-Only Demo

If you want to deploy a **hand-tracking visualization demo** (without hardware control):

1. Create a Streamlit app (`streamlit_app.py`):
```python
import streamlit as st
import cv2
import numpy as np
from hand_tracker import HandTracker, run_webcam_tracker

st.title("AirTune — Hand Tracking Demo")
st.warning("⚠️ This cloud demo shows hand tracking only. Volume/brightness control requires local Windows execution.")

# Note: Full webcam integration requires additional setup for Streamlit
# See: https://docs.streamlit.io/develop/api-reference/media/st.camera_input
```

2. Push to GitHub
3. Connect repository to [Streamlit Community Cloud](https://share.streamlit.io)
4. Deploy — the `requirements.txt` and `packages.txt` will be used automatically

### Files Used for Deployment

- `requirements.txt` — Python dependencies (with platform markers for Windows-only packages)
- `packages.txt` — System dependencies (libgl1, libglib2.0-0 for OpenCV/MediaPipe on Linux)
- `.gitignore` — Excludes cache, virtual environments, but keeps `hand_landmarker.task`

## 📁 Project Structure

```
AirTune/
├── hand_landmarker.task      # MediaPipe hand landmarker model (required)
├── hand_tracker.py           # Core hand tracking module
├── gesture_control.py        # Volume/brightness gesture control
├── requirements.txt          # Python dependencies
├── packages.txt              # System dependencies for Linux deployment
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## 🔧 Configuration

### HandTracker Parameters
```python
HandTracker(
    model_path="hand_landmarker.task",
    num_hands=2,
    min_detection_confidence=0.5,
    min_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=VisionTaskRunningMode.VIDEO  # or IMAGE
)
```

### GestureController Parameters
```python
GestureController(
    volume_config=ControlConfig(
        min_distance=0.02,    # Pinch = minimum
        max_distance=0.25,    # Spread = maximum
        min_value=0.0,        # 0%
        max_value=100.0,      # 100%
        dead_zone=0.01,       # Ignore tiny movements
        smoothing=0.3         # 0-1, higher = smoother
    ),
    brightness_config=ControlConfig(...)  # Same structure
)
```

## 📄 License

This project is for educational and demonstration purposes.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

**Note**: For full hardware control functionality, run AirTune locally on Windows. The Streamlit Cloud deployment serves only as a hand-tracking visualization demo.