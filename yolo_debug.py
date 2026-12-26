
import cv2
from ultralytics import YOLO

print("Loading YOLO model...")

model = YOLO("yolo26n.pt")

print("\nMODEL INFORMATION")
print("Task:", model.task)
print("Class names:", model.names)
print("Person class:", model.names.get(0))

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera not opened")
    raise SystemExit

success, frame = camera.read()

if not success:
    print("ERROR: Camera frame unavailable")
    camera.release()
    raise SystemExit

print("\nCAMERA INFORMATION")
print("Frame size:", frame.shape)
print("Average brightness:", frame.mean())

print("\nTESTING YOLO...")

results = model.predict(
    source=frame,
    conf=0.001,
    imgsz=960,
    verbose=False
)

print("Total detections:", len(results[0].boxes))

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(
        "Class:", model.names[class_id],
        "Confidence:", round(confidence, 3)
    )

camera.release()
