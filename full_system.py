
import cv2
import time
import math
import traceback
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================
# AI MONITORING SYSTEM - FULL DIAGNOSTIC
# ============================================

POSE_MODEL = "pose_landmarker_lite.task"
FACE_MODEL = "face_landmarker.task"

CAMERA_INDEX = 0
MAX_PEOPLE = 5

POSE_THRESHOLD = 0.35
MOVEMENT_THRESHOLD = 0.045

print("=" * 55)
print("       AI MONITORING SYSTEM STARTING")
print("=" * 55)


# ============================================
# 1. CHECK MODEL FILES
# ============================================

import os

for model_file in [POSE_MODEL, FACE_MODEL]:

    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"Model file missing: {model_file}"
        )

    print("[OK] Model file:", model_file)


# ============================================
# 2. LOAD POSE MODEL
# ============================================

print("\nLoading pose model...")

pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=POSE_MODEL
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=MAX_PEOPLE,
    min_pose_detection_confidence=0.35,
    min_pose_presence_confidence=0.35,
    min_tracking_confidence=0.35
)

pose_detector = vision.PoseLandmarker.create_from_options(
    pose_options
)

print("[OK] Pose model loaded")


# ============================================
# 3. LOAD FACE MODEL
# ============================================

print("\nLoading face model...")

face_options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=FACE_MODEL
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=MAX_PEOPLE,
    min_face_detection_confidence=0.35,
    min_face_presence_confidence=0.35,
    min_tracking_confidence=0.35
)

face_detector = vision.FaceLandmarker.create_from_options(
    face_options
)

print("[OK] Face model loaded")


# ============================================
# 4. OPEN WEBCAM
# ============================================

print("\nConnecting webcam...")

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 880)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 520)

if not camera.isOpened():
    pose_detector.close()
    face_detector.close()
    raise RuntimeError("Cannot open webcam")

print("[OK] Webcam connected")


# ============================================
# 5. TRACKING VARIABLES
# ============================================

tracks = {}

next_person_id = 1

frame_number = 0

previous_print_time = 0

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (28, 30),
    (29, 31), (30, 32)
]


# ============================================
# 6. DRAW POSE
# ============================================

def draw_pose(frame, landmarks):

    height, width = frame.shape[:2]

    for a, b in POSE_CONNECTIONS:

        p1 = landmarks[a]
        p2 = landmarks[b]

        if (
            getattr(p1, "visibility", 1.0) > POSE_THRESHOLD
            and getattr(p2, "visibility", 1.0) > POSE_THRESHOLD
        ):

            point1 = (
                int(p1.x * width),
                int(p1.y * height)
            )

            point2 = (
                int(p2.x * width),
                int(p2.y * height)
            )

            cv2.line(
                frame,
                point1,
                point2,
                (255, 180, 0),
                3
            )

    for point in landmarks:

        if getattr(point, "visibility", 1.0) > POSE_THRESHOLD:

            x = int(point.x * width)
            y = int(point.y * height)

            if 0 <= x < width and 0 <= y < height:

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 255),
                    -1
                )


# ============================================
# 7. PERSON BOUNDING BOX
# ============================================

def get_person_box(landmarks, width, height):

    points = []

    for lm in landmarks:

        if getattr(lm, "visibility", 1.0) > POSE_THRESHOLD:

            x = int(lm.x * width)
            y = int(lm.y * height)

            if 0 <= x < width and 0 <= y < height:
                points.append((x, y))

    if len(points) < 4:
        return None

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    x1 = max(0, min(xs) - 25)
    y1 = max(0, min(ys) - 25)

    x2 = min(width - 1, max(xs) + 25)
    y2 = min(height - 1, max(ys) + 25)

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


# ============================================
# 8. PERSON TRACKING
# ============================================

def assign_person_id(center):

    global next_person_id

    best_id = None
    best_distance = float("inf")

    for person_id, data in tracks.items():

        old_x, old_y = data["center"]

        distance = math.sqrt(
            (center[0] - old_x) ** 2 +
            (center[1] - old_y) ** 2
        )

        if distance < best_distance and distance < 0.15:
            best_distance = distance
            best_id = person_id

    if best_id is None:

        best_id = next_person_id
        next_person_id += 1

    return best_id


# ============================================
# 9. HEAD DIRECTION ESTIMATION
# ============================================

def get_head_direction(face):

    nose = face[1]

    left_eye = face[33]
    right_eye = face[263]

    eye_center = (
        left_eye.x + right_eye.x
    ) / 2

    difference = nose.x - eye_center

    if difference > 0.035:
        return "RIGHT"

    elif difference < -0.035:
        return "LEFT"

    return "FORWARD"


# ============================================
# 10. MAIN CAMERA LOOP
# ============================================

print("\nAll models loaded.")
print("Starting live detection...")
print("Press Q to exit.\n")

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("[ERROR] Cannot read camera frame")
            break

        frame_number += 1

        height, width = frame.shape[:2]

        # Convert camera image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(time.monotonic() * 1000)

        # ------------------------------------
        # A. POSE DETECTION
        # ------------------------------------

        pose_result = pose_detector.detect_for_video(
            mp_image,
            timestamp
        )

        pose_count = len(
            pose_result.pose_landmarks
        )

        # ------------------------------------
        # B. FACE DETECTION
        # ------------------------------------

        face_result = face_detector.detect_for_video(
            mp_image,
            timestamp
        )

        face_count = len(
            face_result.face_landmarks
        )

        # ------------------------------------
        # C. DRAW PEOPLE AND POSE
        # ------------------------------------

        detections = []

        for landmarks in pose_result.pose_landmarks:

            box = get_person_box(
                landmarks,
                width,
                height
            )

            if box is None:
                continue

            x1, y1, x2, y2 = box

            center = (
                ((x1 + x2) / 2) / width,
                ((y1 + y2) / 2) / height
            )

            person_id = assign_person_id(center)

            old = tracks.get(person_id)

            movement = False

            if old:

                old_x, old_y = old["center"]

                distance = math.sqrt(
                    (center[0] - old_x) ** 2 +
                    (center[1] - old_y) ** 2
                )

                movement = distance > MOVEMENT_THRESHOLD

            tracks[person_id] = {
                "center": center,
                "last_seen": frame_number
            }

            detections.append(person_id)

            color = (
                (0, 0, 255)
                if movement
                else (0, 255, 0)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"PERSON ID: {person_id}",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            draw_pose(frame, landmarks)

            if movement:

                cv2.circle(
                    frame,
                    (
                        (x1 + x2) // 2,
                        (y1 + y2) // 2
                    ),
                    45,
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    frame,
                    "MOVEMENT - REVIEW",
                    (x1, min(height - 10, y2 + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

        # Remove stale tracking records
        tracks = {
            pid: data
            for pid, data in tracks.items()
            if frame_number - data["last_seen"] < 15
        }

        # ------------------------------------
        # D. DRAW FACE AND HEAD DIRECTION
        # ------------------------------------

        for face in face_result.face_landmarks:

            direction = get_head_direction(face)

            nose = face[1]

            fx = int(nose.x * width)
            fy = int(nose.y * height)

            cv2.circle(
                frame,
                (fx, fy),
                6,
                (255, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                "HEAD: " + direction,
                (fx + 10, fy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 0, 255),
                2
            )

        # ------------------------------------
        # E. LIVE DASHBOARD
        # ------------------------------------

        cv2.rectangle(
            frame,
            (10, 10),
            (430, 190),
            (20, 20, 20),
            -1
        )

        dashboard = [
            "AI MONITORING SYSTEM",
            f"POSE DETECTED: {pose_count}",
            f"PEOPLE BOXES: {len(detections)}",
            f"FACES DETECTED: {face_count}",
            f"TRACKED PEOPLE: {len(tracks)}",
            "POSE: ACTIVE",
            "FACE: ACTIVE"
        ]

        for i, line in enumerate(dashboard):

            color = (
                (0, 255, 0)
                if i > 0
                else (0, 255, 255)
            )

            cv2.putText(
                frame,
                line,
                (20, 38 + i * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1
            )

        cv2.putText(
            frame,
            "Press Q to quit",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # ------------------------------------
        # F. SHOW WINDOW
        # ------------------------------------

        cv2.imshow(
            "AI MONITORING SYSTEM - FULL TEST",
            frame
        )

        # Print detection status once per second
        now = time.time()

        if now - previous_print_time >= 1:

            print(
                f"Pose: {pose_count} | "
                f"Faces: {face_count} | "
                f"People boxes: {len(detections)}"
            )

            previous_print_time = now

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()

    pose_detector.close()
    face_detector.close()

    cv2.destroyAllWindows()

    print("\nAI MONITORING SYSTEM STOPPED")
