
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera not available")
    detector.close()
    raise SystemExit

print("Face direction detection started!")
print("Press Q to exit.")

timestamp = 0

while True:
    success, frame = camera.read()

    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp += 33

    result = detector.detect_for_video(image, timestamp)

    direction = "FACE NOT DETECTED"

    if result.face_landmarks:
        points = result.face_landmarks[0]

        # Approximate horizontal face orientation
        nose = points[1]
        left_eye = points[33]
        right_eye = points[263]

        eye_center = (left_eye.x + right_eye.x) / 2
        eye_width = abs(right_eye.x - left_eye.x)

        if eye_width > 0.001:
            ratio = (nose.x - eye_center) / eye_width

            if ratio < -0.12:
                direction = "RIGHT"
            elif ratio > 0.12:
                direction = "LEFT"
            else:
                direction = "CENTRE"

        h, w, _ = frame.shape

        for point in [nose, left_eye, right_eye]:
            x = int(point.x * w)
            y = int(point.y * h)

            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    cv2.putText(
        frame,
        f"Face Direction: {direction}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI Monitoring - Face Direction", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()
