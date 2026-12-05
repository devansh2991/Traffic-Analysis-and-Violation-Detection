from ultralytics import YOLO
import cv2
import threading
import time

# Load YOLO model
helmet_model = YOLO(
    r"C:\Users\devan\PycharmProjects\Object-Detection-YOLO\runs\detect\runs\detect\traffic_model_v11-2\weights\best.pt"
)

# Open video
cap = cv2.VideoCapture(
    r"C:\Users\devan\PycharmProjects\Object-Detection-YOLO\Videos\7.mp4"
)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

frame_time = 1.0 / fps

latest_frame = None
detections = []

frame_lock = threading.Lock()
detection_lock = threading.Lock()
running = True


def detect_objects():
    global latest_frame, detections, running

    while running:
        with frame_lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        results = helmet_model(
            frame,
            conf=0.25,
            imgsz=640,
            device=0,
            verbose=False
        )

        new_detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = helmet_model.names[cls]

                new_detections.append(
                    (x1, y1, x2, y2, conf, cls, name)
                )

        with detection_lock:
            detections = new_detections


# Start detection thread
detection_thread = threading.Thread(
    target=detect_objects,
    daemon=True
)
detection_thread.start()

# OpenCV UI window
cv2.namedWindow("Helmet Detection", cv2.WINDOW_NORMAL)

start_time = time.perf_counter()
frame_number = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    with frame_lock:
        latest_frame = frame.copy()

    with detection_lock:
        current_detections = detections.copy()

    # Draw detections
    for x1, y1, x2, y2, conf, cls, name in current_detections:

        if cls == 1:
            color = (0, 0, 255)      # Red
        else:
            color = (0, 255, 0)      # Green

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            1
        )

        cv2.putText(
            frame,
            f"{name} {conf:.2f}",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            1,
            cv2.LINE_AA
        )

    # Resize for display
    h, w = frame.shape[:2]

    max_width = 1280
    max_height = 720

    scale = min(
        max_width / w,
        max_height / h
    )

    display_width = int(w * scale)
    display_height = int(h * scale)

    display_frame = cv2.resize(
        frame,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA
    )

    # Show UI
    cv2.imshow(
        "Helmet Detection",
        display_frame
    )

    # Maintain original video FPS
    frame_number += 1

    target_time = (
        start_time +
        frame_number * frame_time
    )

    sleep_time = (
        target_time -
        time.perf_counter()
    )

    if sleep_time > 0:
        time.sleep(sleep_time)

    # Press Q to exit
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# Cleanup
running = False
cap.release()
cv2.destroyAllWindows()