
from ultralytics import YOLO

print("Loading model...")

model = YOLO("yolo26n.pt")

print("Model loaded!")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.10,
    save=True
)

print("Detection completed!")

for box in results[0].boxes:
    class_id = int(box.cls[0])
    print("Detected:", model.names[class_id])
