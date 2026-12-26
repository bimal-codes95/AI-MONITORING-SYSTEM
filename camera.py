
import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera not available")
    raise SystemExit

print("Press S to capture a test image.")
print("Press Q to exit.")

while True:
    success, frame = camera.read()

    if not success:
        break

    cv2.imshow("Live Camera Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        cv2.imwrite("debug_frame.jpg", frame)
        print("Image saved: debug_frame.jpg")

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
                "Detected:",
                model.names[class_id],
                "Confidence:",
                round(confidence, 3)
            )

        results[0].show()

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
