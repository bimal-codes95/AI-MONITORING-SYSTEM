
import os
import importlib
import cv2

print("\n================================")
print(" AI MONITORING SYSTEM")
print(" COMPLETE SYSTEM DIAGNOSTIC")
print("================================\n")

passed = 0
failed = 0

def check(name, function):
    global passed, failed

    try:
        result = function()
        print(f"[PASS] {name}: {result}")
        passed += 1
    except Exception as error:
        print(f"[FAIL] {name}: {error}")
        failed += 1


# 1. Python packages
packages = [
    "cv2",
    "numpy",
    "fastapi",
    "uvicorn",
    "ultralytics",
    "mediapipe"
]

for package in packages:
    check(
        f"Package: {package}",
        lambda p=package: importlib.import_module(p).__name__
    )


# 2. OpenCV
check(
    "OpenCV CascadeClassifier",
    lambda: hasattr(cv2, "CascadeClassifier")
)

check(
    "OpenCV version",
    lambda: cv2.__version__
)


# 3. Project files
files = [
    "camera.py",
    "human_detection.py",
    "pose_detection.py",
    "head_movement.py",
    "person_tracking.py",
    "yolo26n.pt",
    "pose_landmarker_lite.task",
    "face_landmarker.task",
    "app/main.py"
]

for file in files:
    check(
        f"File: {file}",
        lambda f=file: "Found" if os.path.isfile(f)
        else (_ for _ in ()).throw(FileNotFoundError(f))
    )


# 4. YOLO model
def check_yolo():
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")

    if model.task != "detect":
        raise RuntimeError("Unexpected model task")

    return f"Loaded; person class = {model.names[0]}"

check("YOLO model", check_yolo)


# 5. MediaPipe pose model
def check_pose():
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="pose_landmarker_lite.task"
        )
    )

    detector = vision.PoseLandmarker.create_from_options(options)
    detector.close()

    return "Model loaded"

check("MediaPipe Pose", check_pose)


# 6. MediaPipe face model
def check_face():
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="face_landmarker.task"
        )
    )

    detector = vision.FaceLandmarker.create_from_options(options)
    detector.close()

    return "Model loaded"

check("MediaPipe Face", check_face)


# 7. FastAPI application
def check_api():
    from app.main import app
    return f"Loaded; {len(app.routes)} routes"

check("FastAPI application", check_api)


# 8. Camera test
def check_camera():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    try:
        if not camera.isOpened():
            raise RuntimeError("Camera unavailable")

        success, frame = camera.read()

        if not success:
            raise RuntimeError("Could not read camera frame")

        return f"Working; resolution = {frame.shape[1]}x{frame.shape[0]}"
    finally:
        camera.release()

check("Webcam DirectShow", check_camera)


# Final report
print("\n================================")
print(" FINAL SYSTEM REPORT")
print("================================")

print("PASSED:", passed)
print("FAILED:", failed)

if failed == 0:
    print("STATUS: ALL CHECKS PASSED")
else:
    print("STATUS: SOME COMPONENTS NEED ATTENTION")

print("================================")
