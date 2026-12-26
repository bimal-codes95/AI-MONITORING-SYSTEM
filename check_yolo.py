
import cv2
from ultralytics import YOLO

print("Loading YOLO model...")

model = YOLO("yolo26n.pt")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera unavailable")
    raise SystemExit

print("YOLO human detection started!")

while True:
    success, frame = camera.read()

    if not success:
        print("Frame reading failed")
        break

    results = model.predict(
        source=frame,
        conf=0.15,
        imgsz=640,
        verbose=False
    )

    people_count = 0

    for box in results[0].boxes:
        class_id = int(box.cls[0])

        if class_id == 0:
            people_count += 1

    output = results[0].plot()

    cv2.putText(
        output,
        f"People Detected: {people_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI Monitoring - Human Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
