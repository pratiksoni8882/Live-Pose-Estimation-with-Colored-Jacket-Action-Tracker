# TRACK THE PERSON WEARING THE COLOURED JACKET

import argparse
import cv2
import numpy as np
import math
from collections import deque
from ultralytics import YOLO
from rtmlib import RTMPose

# =========================================================
# COMMAND-LINE ARGUMENTS
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Live Pose Estimation & Colored-Jacket Action Tracker"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g., '0') or path to video file (default: '0')"
    )
    parser.add_argument(
        "--color",
        type=str,
        default="RED",
        choices=["RED", "ORANGE", "YELLOW", "GREEN", "BLUE", "PINK"],
        help="Target jacket color to track (default: RED)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Execution device for RTMPose hand model (default: cpu)"
    )
    return parser.parse_args()

args = parse_args()

# =========================================================
# CONFIGURATION
# =========================================================

VIDEO_SOURCE = int(args.source) if args.source.isdigit() else args.source

MODEL_PATH = "yolov8n-pose.pt"

CONFIDENCE = 0.40
KP_CONFIDENCE = 0.25

# Jacket colour worn by the person whose actions count
JACKET_COLOR = "RED"        # RED, ORANGE, YELLOW, GREEN, BLUE, PINK
MIN_COLOR_RATIO = 0.35      # part of the torso that must show the colour
MISSING_LIMIT = 10          # frames without the jacket before histories reset

# OpenCV HSV ranges (hue 0-179). Tune for your jacket and lighting.
COLOR_RANGES = {
    "RED":    [((0, 120, 70), (8, 255, 255)),
               ((170, 120, 70), (179, 255, 255))],
    "ORANGE": [((9, 130, 90), (20, 255, 255))],
    "YELLOW": [((21, 100, 100), (34, 255, 255))],
    "GREEN":  [((40, 80, 50), (85, 255, 255))],
    "BLUE":   [((95, 100, 50), (130, 255, 255))],
    "PINK":   [((145, 80, 80), (169, 255, 255))],
}

HISTORY_LENGTH = 10

HAND_THRESHOLD = 0.012
BODY_THRESHOLD = 0.012

BEND_THRESHOLD = 30

# Pinch / grab with RTMPose hand (21 keypoints)
HAND_MODEL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"
)
HAND_DEVICE = "cpu"         # "cuda" if onnxruntime-gpu is installed
HAND_KP_CONFIDENCE = 0.30
PINCH_RATIO = 0.35          # thumb-index gap / palm size
GRAB_FINGERS = 3            # curled fingers (of 4) that make a grab
GESTURE_HOLD_FRAMES = 3     # frames a gesture must stay before it counts

# =========================================================
# COCO KEYPOINT INDEXES
# =========================================================

NOSE = 0

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_ELBOW = 7
RIGHT_ELBOW = 8

LEFT_WRIST = 9
RIGHT_WRIST = 10

LEFT_HIP = 11
RIGHT_HIP = 12

LEFT_KNEE = 13
RIGHT_KNEE = 14

LEFT_ANKLE = 15
RIGHT_ANKLE = 16



# =========================================================
# INITIALIZATION
# =========================================================

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open video file")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

hand_model = RTMPose(
    HAND_MODEL,
    model_input_size=(256, 256),
    backend="onnxruntime",
    device=HAND_DEVICE
)

# Separate state for each hand, so either one (or both) can act
hand_state = {
    side: {"candidate": "NONE", "count": 0, "gesture": "NONE"}
    for side in ("LEFT", "RIGHT")
}

left_history = deque(maxlen=HISTORY_LENGTH)
right_history = deque(maxlen=HISTORY_LENGTH)
body_history = deque(maxlen=HISTORY_LENGTH)

previous_hip_y = None
previous_knee_angle = None

last_center = None      # where the jacket wearer was last seen
missing_frames = 0

WINDOW_NAME = "Jacket Person Action and Gesture Detection"

# =========================================================
# KEYPOINT FUNCTIONS
# =========================================================

def get_point(points, conf, index):

    if conf is not None:

        if conf[index] < KP_CONFIDENCE:
            return None

    p = points[index]

    if not np.isfinite(p).all():
        return None

    if p[0] == 0 and p[1] == 0:
        return None

    return p.astype(float)


def midpoint(a, b):

    if a is None or b is None:
        return None

    return (a + b) / 2


def calculate_angle(a, b, c):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    if denominator < 0.0001:
        return None

    cosine = np.dot(ba, bc) / denominator

    cosine = np.clip(cosine, -1, 1)

    return math.degrees(
        math.acos(cosine)
    )


# =========================================================
# FIND THE JACKET WEARER

def jacket_ratio(hsv, person):

    points = person["points"]
    conf = person["confidence"]
    x1, y1, x2, y2 = person["box"]

    ls = get_point(points, conf, LEFT_SHOULDER)
    rs = get_point(points, conf, RIGHT_SHOULDER)

    if ls is None or rs is None:
        return 0.0

    lh = get_point(points, conf, LEFT_HIP)
    rh = get_point(points, conf, RIGHT_HIP)

    # Hips out of view: estimate them below the shoulders
    drop = np.array([0, max(np.linalg.norm(ls - rs), 0.25 * (y2 - y1))])

    if lh is None:
        lh = ls + drop

    if rh is None:
        rh = rs + drop

    torso = np.array([ls, rs, rh, lh], dtype=np.int32)

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    cv2.fillConvexPoly(mask, cv2.convexHull(torso), 255)

    # Widen the outline so a side view still covers the jacket
    cv2.polylines(
        mask, [torso], True, 255, max(3, int(0.08 * (x2 - x1)))
    )

    color = np.zeros_like(mask)

    for low, high in COLOR_RANGES[JACKET_COLOR]:
        color |= cv2.inRange(hsv, np.array(low), np.array(high))

    area = cv2.countNonZero(mask)

    if area == 0:
        return 0.0

    return cv2.countNonZero(color & mask) / area


def find_jacket_person(frame, people):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    wearers = []

    for person in people:

        ratio = jacket_ratio(hsv, person)

        if ratio >= MIN_COLOR_RATIO:
            wearers.append((ratio, person))

    if not wearers:
        return None

    # First sighting: strongest colour match.
    # Afterwards: the match nearest to where the wearer was.
    if last_center is None:
        return max(wearers, key=lambda w: w[0])[1]

    return min(
        wearers,
        key=lambda w: np.linalg.norm(box_center(w[1]["box"]) - last_center)
    )[1]


def box_center(box):

    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


# =========================================================
# BODY ACTION DETECTION
# =========================================================

def detect_body_action(points, conf, width, height):

    global previous_hip_y
    global previous_knee_angle

    nose = get_point(points, conf, NOSE)

    ls = get_point(points, conf, LEFT_SHOULDER)
    rs = get_point(points, conf, RIGHT_SHOULDER)

    lh = get_point(points, conf, LEFT_HIP)
    rh = get_point(points, conf, RIGHT_HIP)

    lk = get_point(points, conf, LEFT_KNEE)
    rk = get_point(points, conf, RIGHT_KNEE)

    la = get_point(points, conf, LEFT_ANKLE)
    ra = get_point(points, conf, RIGHT_ANKLE)

    shoulder = midpoint(ls, rs)
    hip = midpoint(lh, rh)

    if shoulder is None or hip is None:

        return ["POSTURE UNCLEAR"]

    actions = []

    # ----------------------------------------------
    # TORSO ANGLE
    # ----------------------------------------------

    dx = shoulder[0] - hip[0]
    dy = hip[1] - shoulder[1]

    torso_angle = abs(
        math.degrees(
            math.atan2(dx, dy)
        )
    )

    # ----------------------------------------------
    # KNEE ANGLES
    # ----------------------------------------------

    knee_angles = []

    if lh is not None and lk is not None and la is not None:

        angle = calculate_angle(lh, lk, la)

        if angle is not None:
            knee_angles.append(angle)

    if rh is not None and rk is not None and ra is not None:

        angle = calculate_angle(rh, rk, ra)

        if angle is not None:
            knee_angles.append(angle)

    knee_angle = (
        np.mean(knee_angles)
        if knee_angles else None
    )

    # ----------------------------------------------
    # SITTING AND SQUATTING
    # ----------------------------------------------

    hip_ratio = (
        hip[1] - shoulder[1]
    ) / height

    if knee_angle is not None:

        if knee_angle < 105:

            actions.append("SITTING")

        elif knee_angle < 140:

            actions.append("SQUATTING")

    # ----------------------------------------------
    # BENDING FORWARD
    # ----------------------------------------------

    head_below_hip = (
        nose is not None
        and nose[1] > hip[1] + 0.02 * height
    )

    if (
        not actions
        and head_below_hip
    ):

        actions.append("BENDING FORWARD")

    elif (
        not actions
        and torso_angle > BEND_THRESHOLD
    ):

        if dx > 0:

            actions.append("BENDING RIGHT")

        else:

            actions.append("BENDING LEFT")

    # ----------------------------------------------
    # BENDING BACKWARD (APPROXIMATE)
    # ----------------------------------------------

    if (
        not actions
        and nose is not None
        and torso_angle > BEND_THRESHOLD
        and nose[1] < shoulder[1] - 0.08 * height
    ):

        actions.append("BENDING BACKWARD")

    # ----------------------------------------------
    # BODY MOVEMENT
    # ----------------------------------------------

    body_history.append((
        hip[0] / width,
        hip[1] / height
    ))

    if len(body_history) >= HISTORY_LENGTH:

        start = np.array(body_history[0])
        end = np.array(body_history[-1])

        dx_body = end[0] - start[0]
        dy_body = end[1] - start[1]

        if (
            abs(dx_body) > BODY_THRESHOLD
            or abs(dy_body) > BODY_THRESHOLD
        ):

            actions.append("BODY MOVING")

    # ----------------------------------------------
    # STANDING UP
    # ----------------------------------------------

    if (
        previous_hip_y is not None
        and knee_angle is not None
        and previous_knee_angle is not None
    ):

        rising = (
            previous_hip_y - hip[1]
        ) / height

        extending = (
            knee_angle > previous_knee_angle + 2
        )

        if rising > 0.015 and extending:

            actions.append("STANDING UP")

    # ----------------------------------------------
    # STANDING
    # ----------------------------------------------

    if not actions:

        if (
            knee_angle is not None
            and knee_angle > 150
            and torso_angle < 25
        ):

            actions.append("STANDING")

        else:

            actions.append("BODY ACTION DETECTING")

    previous_hip_y = hip[1]

    if knee_angle is not None:
        previous_knee_angle = knee_angle

    return actions


# =========================================================
# HAND GESTURE DETECTION
# =========================================================

def detect_hand_direction(history):

    if len(history) < HISTORY_LENGTH:

        return "DETECTING"

    start = np.array(history[0])
    end = np.array(history[-1])

    dx = end[0] - start[0]
    dy = end[1] - start[1]

    distance = np.sqrt(
        dx * dx + dy * dy
    )

    if distance < HAND_THRESHOLD:

        return "STATIONARY"

    angle = math.degrees(
        math.atan2(-dy, dx)
    )

    if angle < 0:
        angle += 360

    directions = [

        "RIGHT SIDE",
        "RIGHT TOP SIDE",
        "TOP SIDE",
        "LEFT TOP SIDE",
        "LEFT SIDE",
        "LEFT BOTTOM SIDE",
        "DOWN SIDE",
        "RIGHT BOTTOM SIDE"

    ]

    index = int((angle + 22.5) / 45) % 8

    return directions[index]


# =========================================================
# PINCH AND GRAB (EITHER PALM)
# =========================================================

def classify_palm(kp, scores):

    needed = [0, 4, 5, 6, 8, 9, 10, 12, 14, 16, 17, 18, 20]

    if np.mean(scores[needed]) < HAND_KP_CONFIDENCE:
        return "NONE"

    def dist(a, b):
        return np.linalg.norm(kp[a] - kp[b])

    # Two palm measures, so a tilted hand does not shrink the scale
    palm = max(dist(0, 9), 1.3 * dist(5, 17))

    if palm < 1:
        return "NONE"

    # A finger is curled when its tip is nearer the wrist than its middle joint
    curled = sum(
        dist(0, tip) < dist(0, pip)
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )

    # Pinch: thumb and index tips touch, index still reaching out
    if dist(4, 8) / palm < PINCH_RATIO and dist(0, 8) / palm > 1.15:
        return "PINCH"

    if curled >= GRAB_FINGERS:
        return "GRAB"

    return "OPEN"


def detect_palm(frame, points, conf, wrist_id, elbow_id, box):

    wrist = get_point(points, conf, wrist_id)

    if wrist is None:
        return "NONE", None

    elbow = get_point(points, conf, elbow_id)

    side = max(60.0, 0.28 * (box[3] - box[1]))
    center = wrist

    if elbow is not None:

        forearm = wrist - elbow
        side = max(side, 1.6 * np.linalg.norm(forearm))

        # The palm lies beyond the wrist, along the forearm
        center = wrist + 0.35 * forearm

    hand_box = [
        center[0] - side / 2, center[1] - side / 2,
        center[0] + side / 2, center[1] + side / 2
    ]

    kp, scores = hand_model(frame, bboxes=[hand_box])
    kp, scores = kp[0], scores[0]

    # Reject a hand that is not attached to this child's wrist
    # (for example the instructor's hand close by)
    if np.linalg.norm(kp[0] - wrist) > 0.30 * side:
        return "NONE", None

    gesture = classify_palm(kp, scores)

    return gesture, (kp if gesture != "NONE" else None)


def update_gesture(name, raw):

    state = hand_state[name]

    if raw == state["candidate"]:
        state["count"] += 1

    else:
        state["candidate"] = raw
        state["count"] = 1

    if state["count"] >= GESTURE_HOLD_FRAMES and raw != state["gesture"]:

        state["gesture"] = raw

        if raw in ("PINCH", "GRAB"):
            print(name, "PALM:", raw)

    return state["gesture"]


def reset_hand_state():

    for state in hand_state.values():
        state.update(candidate="NONE", count=0, gesture="NONE")


# =========================================================
# SKELETON DRAWING
# =========================================================

def draw_skeleton(frame, points, conf):

    skeleton = [

        (5, 6),

        (5, 7), (7, 9),

        (6, 8), (8, 10),

        (5, 11), (6, 12),

        (11, 12),

        (11, 13), (13, 15),

        (12, 14), (14, 16)

    ]

    for a, b in skeleton:

        pa = get_point(points, conf, a)
        pb = get_point(points, conf, b)

        if pa is None or pb is None:
            continue

        cv2.line(
            frame,
            tuple(pa.astype(int)),
            tuple(pb.astype(int)),
            (0, 255, 0),
            2
        )

    for index in range(17):

        p = get_point(points, conf, index)

        if p is None:
            continue

        color = (0, 0, 255)

        if index == LEFT_WRIST:
            color = (255, 100, 0)

        elif index == RIGHT_WRIST:
            color = (0, 165, 255)

        cv2.circle(
            frame,
            tuple(p.astype(int)),
            5,
            color,
            -1
        )


# =========================================================
# YOLO POSE DETECTION
# =========================================================

def get_people(frame):

    result = model.predict(
        frame,
        classes=[0],
        conf=CONFIDENCE,
        verbose=False
    )[0]

    if (
        result.boxes is None
        or result.keypoints is None
        or len(result.boxes) == 0
    ):

        return []

    boxes = result.boxes.xyxy.cpu().numpy()

    keypoints = result.keypoints.xy.cpu().numpy()

    if result.keypoints.conf is not None:

        kp_conf = result.keypoints.conf.cpu().numpy()

    else:

        kp_conf = [None] * len(boxes)

    return [
        {"box": boxes[i], "points": keypoints[i], "confidence": kp_conf[i]}
        for i in range(len(boxes))
    ]


# =========================================================
# RESET FUNCTION
# =========================================================

def reset_histories():

    global previous_hip_y
    global previous_knee_angle

    left_history.clear()
    right_history.clear()
    body_history.clear()

    previous_hip_y = None
    previous_knee_angle = None

    reset_hand_state()


# =========================================================
# MAIN VIDEO LOOP
# =========================================================

print("Looking for the " + JACKET_COLOR + " jacket. Q = Quit")

while True:

    ret, frame = cap.read()

    if not ret:

        print("Video completed.")

        break

    height, width = frame.shape[:2]

    # -----------------------------------------------
    # FIND THE PERSON WEARING THE JACKET
    # -----------------------------------------------

    pose_person = find_jacket_person(frame, get_people(frame))

    if pose_person is not None:

        last_center = box_center(pose_person["box"])
        missing_frames = 0

    else:

        missing_frames += 1

        # Forget old movement and position after a real loss
        if missing_frames == MISSING_LIMIT:

            last_center = None
            reset_histories()

    # -----------------------------------------------
    # PROCESS BODY AND HANDS
    # -----------------------------------------------

    if pose_person is not None:

        points = pose_person["points"]

        conf = pose_person["confidence"]

        box = pose_person["box"]

        x1, y1, x2, y2 = map(int, box)

        # -------------------------------------------
        # BODY ACTIONS
        # -------------------------------------------

        body_actions = detect_body_action(
            points,
            conf,
            width,
            height
        )

        # -------------------------------------------
        # LEFT HAND
        # -------------------------------------------

        left_wrist = get_point(
            points,
            conf,
            LEFT_WRIST
        )

        if left_wrist is not None:

            left_history.append((
                left_wrist[0] / width,
                left_wrist[1] / height
            ))

        left_direction = detect_hand_direction(
            left_history
        )

        # -------------------------------------------
        # RIGHT HAND
        # -------------------------------------------

        right_wrist = get_point(
            points,
            conf,
            RIGHT_WRIST
        )

        if right_wrist is not None:

            right_history.append((
                right_wrist[0] / width,
                right_wrist[1] / height
            ))

        right_direction = detect_hand_direction(
            right_history
        )

        # -------------------------------------------
        # PINCH / GRAB, EITHER PALM
        # -------------------------------------------

        palm_gestures = {}
        palm_points = []

        for name, wrist_id, elbow_id in (
            ("LEFT", LEFT_WRIST, LEFT_ELBOW),
            ("RIGHT", RIGHT_WRIST, RIGHT_ELBOW)
        ):

            raw, kp = detect_palm(
                frame, points, conf, wrist_id, elbow_id, box
            )

            palm_gestures[name] = update_gesture(name, raw)

            if kp is not None:
                palm_points.append(kp)

        # -------------------------------------------
        # DRAW SELECTED PERSON
        # -------------------------------------------

        cv2.rectangle(
            frame,
            (max(0, x1), max(0, y1)),
            (min(width - 1, x2), min(height - 1, y2)),
            (0, 255, 0),
            3
        )

        draw_skeleton(
            frame,
            points,
            conf
        )

        # -------------------------------------------
        # DISPLAY TRACKING STATUS
        # -------------------------------------------

        cv2.putText(
            frame,
            JACKET_COLOR + " JACKET TRACKED",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        # -------------------------------------------
        # DISPLAY BODY ACTIONS
        # -------------------------------------------

        for i, action in enumerate(body_actions):

            cv2.putText(
                frame,
                "BODY: " + action,
                (15, 100 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        # -------------------------------------------
        # DISPLAY LEFT HAND
        # -------------------------------------------

        cv2.putText(
            frame,
            "LEFT HAND: " + left_direction,
            (15, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 100, 0),
            2
        )

        # -------------------------------------------
        # DISPLAY RIGHT HAND
        # -------------------------------------------

        cv2.putText(
            frame,
            "RIGHT HAND: " + right_direction,
            (15, 245),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2
        )

        # -------------------------------------------
        # DISPLAY PINCH / GRAB
        # -------------------------------------------

        for kp in palm_points:

            for p in kp:
                cv2.circle(frame, tuple(p.astype(int)), 2, (255, 0, 255), -1)

        for i, (name, gesture) in enumerate(palm_gestures.items()):

            cv2.putText(
                frame,
                name + " PALM: " + gesture,
                (15, 285 + i * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 0, 255),
                2
            )

    else:

        reset_hand_state()

        cv2.putText(
            frame,
            "WAITING FOR " + JACKET_COLOR + " JACKET",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # -----------------------------------------------
    # DISPLAY VIDEO
    # -----------------------------------------------

    cv2.imshow(
        WINDOW_NAME,
        frame
    )

    key = cv2.waitKey(
        max(1, int(1000 / fps))
    ) & 0xFF

    if key == ord('q'):

        break

# =========================================================
# RELEASE RESOURCES
# =========================================================

cap.release()

cv2.destroyAllWindows()

print("Detection completed.")
