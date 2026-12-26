
from ultralytics import YOLO

print("Loading YOLO model...")

model = YOLO("yolo26n.pt")

print("Testing on sample image...")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.25,
    verbose=False
)

print("Total objects:", len(results[0].boxes))

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(
        "Detected:",
        model.names[class_id],
        "Confidence:",
        round(confidence, 2)
    )

results[0].show()
