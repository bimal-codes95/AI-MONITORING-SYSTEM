
import cv2

# Load OpenCV's built-in upper-body detector
cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_upperbody.xml"
)

detector = cv2.CascadeClassifier(cascade_path)

if detector.empty():
    print("ERROR: Could not load Haar Cascade")
    raise SystemExit

# Open webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera not available")
    raise SystemExit

# Detection zone
zone_x = 100
zone_y = 100
zone_width = 400
zone_height = 300

print("Human detection started!")
print("Press Q to exit.")

while True:

    success, frame = camera.read()

    if not success:
        print("Camera frame unavailable")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect upper bodies
    bodies = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    people_count = len(bodies)
    zone_count = 0

    # Draw detection zone
    cv2.rectangle(
        frame,
        (zone_x, zone_y),
        (zone_x + zone_width, zone_y + zone_height),
        (0, 255, 0),
        2
    )

    for (x, y, w, h) in bodies:

        center_x = x + w // 2
        center_y = y + h // 2

        inside_zone = (
            zone_x < center_x < zone_x + zone_width
            and zone_y < center_y < zone_y + zone_height
        )

        if inside_zone:
            zone_count += 1

        # Draw detection box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            "Upper Body",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    # Display count
    cv2.putText(
        frame,
        f"Detected: {people_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Inside Zone: {zone_count}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow("AI Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
