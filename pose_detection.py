
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_lite.task"

# Load pose model
base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=5
)

landmarker = vision.PoseLandmarker.create_from_options(
    options
)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera not available")
    landmarker.close()
    raise SystemExit

print("Pose detection started!")
print("Press Q to exit.")

timestamp = 0

while True:
    success, frame = camera.read()

    if not success:
        print("Camera frame unavailable")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp += 33

    result = landmarker.detect_for_video(
        mp_image,
        timestamp
    )

    h, w, _ = frame.shape
    pose_count = len(result.pose_landmarks)

    for landmarks in result.pose_landmarks:

        # Draw pose points
        for landmark in landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )

        # Draw selected body connections
        connections = [
            (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16),
            (11, 23), (12, 24),
            (23, 24), (23, 25), (25, 27),
            (24, 26), (26, 28)
        ]

        for start, end in connections:
            p1 = landmarks[start]
            p2 = landmarks[end]

            x1, y1 = int(p1.x * w), int(p1.y * h)
            x2, y2 = int(p2.x * w), int(p2.y * h)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

    cv2.putText(
        frame,
        f"People with pose detected: {pose_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI Monitoring - Pose Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
landmarker.close()
cv2.destroyAllWindows()
