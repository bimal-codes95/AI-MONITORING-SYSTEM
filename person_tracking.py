
import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera error!")
    raise SystemExit

print("Detection test started")

while True:
    success, frame = camera.read()

    if not success:
        break

    results = model.predict(
        frame,
        conf=0.10,
        imgsz=640,
        verbose=False
    )

    people = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])

        if class_id == 0:
            people.append(box)

    print("People detected:", len(people))

    output = results[0].plot()

    cv2.putText(
        output,
        f"People: {len(people)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO Detection Test", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
