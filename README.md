# Live Pose Estimation & Colored-Jacket Action Tracker

A real-time computer vision system that identifies a specific person wearing a target-colored jacket (Red, Orange, Yellow, Green, Blue, or Pink) from a live webcam or video stream, tracks their full-body pose, and classifies body movements, 8-way hand movement directions, and fine palm gestures (`PINCH`, `GRAB`, `OPEN`).

---

## Table of Contents
1. [Key Features](#key-features)
2. [System Architecture & Execution Flow](#system-architecture--execution-flow)
3. [Frame-by-Frame Processing Pipeline](#frame-by-frame-processing-pipeline)
4. [Detected Actions, Directions & Gestures](#detected-actions-directions--gestures)
5. [Project Structure](#project-structure)
6. [Installation & Setup](#installation--setup)
7. [Usage & Command-Line Options](#usage--command-line-options)
8. [Configuration & HSV Color Ranges](#configuration--hsv-color-ranges)
9. [Dependencies & Technical References](#dependencies--technical-references)
10. [License](#license)

---

## Key Features
- **Target Person Isolation:** Filters multi-person detections using HSV color-space masking over the torso polygon (`shoulder` to `hip` keypoints) so only the person wearing the target-colored jacket is tracked.
- **Spatial Lock & Recovery:** Tracks the target's bounding box center (`last_center`) across frames to prevent identity switching and automatically resets histories if the target leaves the frame for `MISSING_LIMIT` (10) frames.
- **Full-Body Posture & Action Recognition:** Computes torso tilt angles, knee joint angles, and hip vertical/horizontal displacement to detect 9 distinct body states and transitions.
- **8-Direction Hand Trajectory Tracking:** Uses a 10-frame sliding window (`HISTORY_LENGTH = 10`) on normalized wrist coordinates to classify left and right hand movement directions.
- **Fine Palm Gesture Classification:** Crops dynamic hand bounding boxes along the forearm vector and runs 21-keypoint hand pose estimation (`RTMPose`) with temporal smoothing (`GESTURE_HOLD_FRAMES = 3`) to recognize `PINCH`, `GRAB`, and `OPEN` gestures on either hand.

---

## System Architecture & Execution Flow

1. **Video Capture & Model Initialization**
   - Opens a live webcam stream (`0`) or a video file via OpenCV (`cv2.VideoCapture`).
   - Initializes **YOLOv8-Pose** (`yolov8n-pose.pt`) for multi-person detection and 17 COCO body keypoints.
   - Initializes **RTMPose-Hand** (`rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256`) via ONNX Runtime for 21-keypoint hand landmark detection.

2. **Target Identification (Color-Based Torso Filtering)**
   - Converts each BGR frame into **HSV color space**.
   - Constructs a convex torso polygon using left/right shoulder and hip keypoints (estimating hip positions below the shoulders if occluded).
   - Evaluates the pixel ratio matching `JACKET_COLOR` against `MIN_COLOR_RATIO` (`0.35`).
   - Locks onto the highest color ratio on first detection, then maintains lock on the candidate nearest to `last_center`.

3. **Full-Body Action Classification**
   - Measures torso angle (`atan2(dx, dy)`) and bilateral knee angles (`hip-knee-ankle`).
   - Evaluates postures (`SITTING`, `SQUATTING`, `STANDING`), directional leaning (`BENDING FORWARD`, `BENDING BACKWARD`, `BENDING LEFT`, `BENDING RIGHT`), and dynamic transitions (`STANDING UP`, `BODY MOVING`).

4. **Hand Trajectory & Palm Gesture Recognition**
   - **Wrist Trajectory:** Tracks normalized `(x, y)` wrist positions over 10 frames and maps displacement vectors (`>= HAND_THRESHOLD`) to 8 compass-style directions or `STATIONARY`.
   - **Palm Landmarks:** Projects a dynamic crop box beyond each wrist along the elbow-to-wrist forearm vector, verifies wrist attachment (`<= 0.30 * side`), and classifies finger curl ratios and thumb-to-index distance into `PINCH`, `GRAB`, or `OPEN`.

5. **Real-Time HUD Visualization**
   - Renders the green target bounding box, 17-point body skeleton, 21-point hand landmarks, and live status labels in an OpenCV window (`Press 'q' to quit`).

---

## Frame-by-Frame Processing Pipeline

```mermaid
flowchart TD
    A([Start: Read Video Frame]) --> B{Frame Valid?}
    B -- No --> Z([Release Camera & Exit])
    B -- Yes --> C[YOLOv8-Pose Inference<br/>Detect People & 17 Body Keypoints]

    C --> D[Torso HSV Color Masking<br/>Calculate JACKET_COLOR Ratio]
    D --> E{Match >= MIN_COLOR_RATIO?}

    E -- No --> F[Increment missing_frames]
    F --> G{missing_frames == 10?}
    G -- Yes --> H[Reset Position & Action Histories]
    G -- No --> I[Display: WAITING FOR JACKET]
    H --> I
    I --> V

    E -- Yes --> J[Select Target Person<br/>Nearest to last_center]
    J --> K[Update last_center & Reset missing_frames]

    K --> L[Body Action Analysis<br/>Torso & Knee Angles + Hip History]
    K --> M[Wrist Trajectory Tracking<br/>10-Frame Sliding Window -> 8 Directions]
    K --> N[Dynamic Hand Crop + RTMPose<br/>21 Hand Keypoints -> PINCH / GRAB / OPEN]

    L --> O[Overlay Bounding Box, Skeleton & HUD Text]
    M --> O
    N --> O

    O --> V[cv2.imshow Display Frame]
    V --> W{Key 'q' Pressed?}
    W -- Yes --> Z
    W -- No --> A
```

---

## Detected Actions, Directions & Gestures

| Category | Output Labels | Detection Rule / Threshold |
| :--- | :--- | :--- |
| **Body Postures** | `STANDING`, `SITTING`, `SQUATTING` | Knee angle `< 105°` (Sitting), `< 140°` (Squatting), `> 150°` & torso `< 25°` (Standing) |
| **Body Leaning** | `BENDING FORWARD`, `BENDING BACKWARD`, `BENDING LEFT`, `BENDING RIGHT` | Nose below hip (`+0.02 * height`) or torso tilt angle `> 30°` (`BEND_THRESHOLD`) |
| **Body Transitions** | `STANDING UP`, `BODY MOVING`, `POSTURE UNCLEAR`, `BODY ACTION DETECTING` | Hip upward rise `> 0.015 * height` with knee extension; hip shift `> 0.012` (`BODY_THRESHOLD`) |
| **Hand Directions** | `TOP SIDE`, `DOWN SIDE`, `LEFT SIDE`, `RIGHT SIDE`, `LEFT TOP SIDE`, `RIGHT TOP SIDE`, `LEFT BOTTOM SIDE`, `RIGHT BOTTOM SIDE`, `STATIONARY`, `DETECTING` | 10-frame wrist displacement vector angle (`>= 0.012` normalized distance) |
| **Palm Gestures** | `PINCH`, `GRAB`, `OPEN`, `NONE` | Thumb-index ratio `< 0.35` (`PINCH`); `>= 3` curled fingers (`GRAB`); held for `3` frames |

---

## Project Structure

```text
├── track_jacket_actions.py   # Main application script with CLI arguments
├── requirements.txt          # Python package dependencies
├── .gitignore                # Excludes venv, model weights (*.pt, *.onnx), and videos
├── LICENSE                   # MIT License
└── README.md                 # Project documentation and pipeline flowchart
```

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create & Activate a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows:
venv\Scriptsctivate
# macOS / Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: On first execution, `yolov8n-pose.pt` and the RTMPose ONNX hand model weights will download automatically.)*

---

## Usage & Command-Line Options

Run the tracker directly from the terminal using optional flags:

```bash
# 1. Default: Live webcam (index 0) tracking a RED jacket on CPU
python track_jacket_actions.py

# 2. Track a BLUE jacket in a recorded video file
python track_jacket_actions.py --source child_instructor_8_actions.mp4 --color BLUE

# 3. Track a GREEN jacket on webcam using NVIDIA GPU (requires onnxruntime-gpu)
python track_jacket_actions.py --source 0 --color GREEN --device cuda
```

### CLI Arguments

| Flag | Default | Options | Description |
| :--- | :--- | :--- | :--- |
| `--source` | `0` | Camera index (`0`, `1`, ...) or video path | Video input source |
| `--color` | `RED` | `RED`, `ORANGE`, `YELLOW`, `GREEN`, `BLUE`, `PINK` | Target jacket color to filter and track |
| `--device` | `cpu` | `cpu`, `cuda` | Inference device for the RTMPose hand model |

Press **`q`** at any time in the display window to stop tracking and release resources.

---

## Configuration & HSV Color Ranges

If lighting conditions vary, you can fine-tune the OpenCV HSV thresholds (`Hue: 0–179`, `Saturation: 0–255`, `Value: 0–255`) and detection parameters inside `track_jacket_actions.py`:

| Parameter | Default Value | Purpose |
| :--- | :--- | :--- |
| `CONFIDENCE` | `0.40` | Minimum YOLOv8 person detection confidence |
| `KP_CONFIDENCE` | `0.25` | Minimum COCO body keypoint confidence |
| `MIN_COLOR_RATIO` | `0.35` | Minimum fraction of torso mask matching `JACKET_COLOR` |
| `MISSING_LIMIT` | `10` | Consecutive lost frames before resetting tracking state |
| `HISTORY_LENGTH` | `10` | Sliding window size (frames) for hand and body motion |
| `HAND_KP_CONFIDENCE` | `0.30` | Minimum average confidence across 13 core hand keypoints |
| `PINCH_RATIO` | `0.35` | Maximum normalized thumb-to-index tip distance for `PINCH` |
| `GRAB_FINGERS` | `3` | Minimum curled fingers (out of 4) required for `GRAB` |
| `GESTURE_HOLD_FRAMES` | `3` | Consecutive frames required to confirm a palm gesture |

### Default HSV Ranges (`COLOR_RANGES`)
- **RED:** `[(0, 120, 70) -> (8, 255, 255)]` and `[(170, 120, 70) -> (179, 255, 255)]`
- **ORANGE:** `[(9, 130, 90) -> (20, 255, 255)]`
- **YELLOW:** `[(21, 100, 100) -> (34, 255, 255)]`
- **GREEN:** `[(40, 80, 50) -> (85, 255, 255)]`
- **BLUE:** `[(95, 100, 50) -> (130, 255, 255)]`
- **PINK:** `[(145, 80, 80) -> (169, 255, 255)]`

---

## Dependencies & Technical References

### Python Libraries (`requirements.txt`)
- `opencv-python>=4.8.0` — Video capture, HSV color masking, geometric drawing, and HUD rendering
- `numpy>=1.24.0` — Vector math, Euclidean distance norms, and angle calculations
- `ultralytics>=8.0.0` — YOLOv8-Pose (`yolov8n-pose.pt`) 17-keypoint human pose estimation
- `rtmlib>=0.0.13` — Lightweight ONNX wrapper for MMPose / RTMPose models
- `onnxruntime>=1.16.0` — Cross-platform inference engine for the 21-keypoint hand model

### Model & Framework References
1. **Ultralytics YOLOv8 Pose:** Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. GitHub Repository: `https://github.com/ultralytics/ultralytics`
2. **RTMPose (Real-Time Multi-Person Pose Estimation):** Jiang, T., Lu, P., Zhang, L., Ma, N., Han, R., Lyu, C., Li, Y., & Chen, K. (2023). *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose*. arXiv:2303.07399 (`https://github.com/open-mmlab/mmpose`)
3. **rtmlib (ONNX Runtime Pose Inference):** `https://github.com/Tau-J/rtmlib`
4. **RTMPose-Hand 21-Keypoint Checkpoint:** `rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip` (OpenMMLab Model Zoo)
5. **COCO 17-Keypoint Human Pose Topology:** Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context*. European Conference on Computer Vision (ECCV).
6. **OpenCV (Open Source Computer Vision Library):** Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools (`https://opencv.org/`)

---

## License

This project is distributed under the **MIT License**. See the `LICENSE` file in the repository for full terms.
