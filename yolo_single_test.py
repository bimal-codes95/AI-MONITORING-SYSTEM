
import cv2
from ultralytics import YOLO

print("Loading YOLO model...")
model = YOLO("yolo26n.pt")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise SystemExit("Camera unavailable")

print("Camera connected!")
print("Press S to test detection.")
print("Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Frame unavailable")
        break

    cv2.imshow("Live Camera", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        print("\n--- YOLO TEST STARTED ---")

        print("Frame shape:", frame.shape)
        print("Brightness:", frame.mean())

        results = model.predict(
            source=frame,
            conf=0.001,
            imgsz=640,
            verbose=True
        )

        boxes = results[0].boxes

        print("Total boxes:", len(boxes))

        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            print(
                "Class:", model.names[class_id],
                "| Confidence:", round(confidence, 3)
            )

        annotated = results[0].plot()

        cv2.imshow("YOLO Detection Result", annotated)

        cv2.imwrite("debug_frame.jpg", frame)
        cv2.imwrite("yolo_result.jpg", annotated)

        print("Saved debug_frame.jpg")
        print("Saved yolo_result.jpg")

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
