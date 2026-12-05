
import cv2
import easyocr
import sqlite3
import re
import os
import time

from datetime import datetime
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================



BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = MODEL_PATH = r"C:\Users\devan\PycharmProjects\Object-Detection-YOLO\NumberPlateProject\license-plate-finetune-v1l.pt"

VIDEO_PATH = r"C:\Users\devan\PycharmProjects\Object-Detection-YOLO\Videos\7.mp4"

DB_PATH = os.path.join(BASE_DIR, "number_plates.db")

PLATE_DETECTION_CONFIDENCE = 0.40
OCR_CONFIDENCE_THRESHOLD = 0.90

OCR_INTERVAL = 5
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


# =====================================================
# 2. INITIALIZE DATABASE
# =====================================================

def initialize_database():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detected_plates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate_number TEXT NOT NULL UNIQUE,
            confidence REAL NOT NULL,
            timestamp TEXT NOT NULL,
            frame_number INTEGER
        )
    """)

    conn.commit()
    conn.close()

    print("Database initialized successfully.")


# =====================================================
# 3. SAVE NUMBER PLATE
# =====================================================

def save_plate(plate_number, confidence, frame_number):

    plate_number = re.sub(
        r'[^A-Z0-9]',
        '',
        plate_number.upper()
    )

    if not plate_number:
        return False

    # Reject OCR confidence below 90%
    if confidence < OCR_CONFIDENCE_THRESHOLD:

        print(
            f"[REJECTED] {plate_number} | "
            f"Confidence: {confidence:.2%}"
        )

        return False

    conn = sqlite3.connect(DB_PATH)

    try:

        cursor = conn.cursor()

        # Insert only if the number plate does not exist
        cursor.execute("""
            INSERT OR IGNORE INTO detected_plates
            (plate_number, confidence, timestamp, frame_number)
            VALUES (?, ?, ?, ?)
        """, (
            plate_number,
            confidence,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            frame_number
        ))

        conn.commit()

        if cursor.rowcount == 1:

            print(
                f"[SAVED] {plate_number} | "
                f"Confidence: {confidence:.2%}"
            )

            return True

        else:

            print(f"[DUPLICATE] {plate_number} already exists.")

            return False

    finally:
        conn.close()


# =====================================================
# 4. PREPROCESS NUMBER PLATE
# =====================================================

def preprocess_plate(plate_image):

    gray = cv2.cvtColor(
        plate_image,
        cv2.COLOR_BGR2GRAY
    )

    # Increase image size for better OCR
    resized = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # Improve contrast
    enhanced = cv2.equalizeHist(resized)

    # Reduce noise
    filtered = cv2.bilateralFilter(
        enhanced,
        11,
        17,
        17
    )

    return filtered


# =====================================================
# 5. OCR RECOGNITION
# =====================================================

def recognize_plate(plate_image):

    processed = preprocess_plate(plate_image)

    results = reader.readtext(
        processed,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    if not results:
        return None, 0.0

    # Sort detected text from left to right
    results.sort(key=lambda item: min(
        point[0] for point in item[0]
    ))

    recognized_text = ""
    confidences = []

    for detection in results:

        text = detection[1].upper()

        text = re.sub(
            r'[^A-Z0-9]',
            '',
            text
        )

        if text:
            recognized_text += text
            confidences.append(float(detection[2]))

    if not recognized_text or not confidences:
        return None, 0.0

    average_confidence = sum(confidences) / len(confidences)

    # Basic text-length validation
    if len(recognized_text) < 6:
        return None, average_confidence

    return recognized_text, average_confidence


# =====================================================
# 6. LOAD YOLO MODEL
# =====================================================

print("Loading number plate detection model...")

plate_model = YOLO(MODEL_PATH)

print("Model classes:", plate_model.names)


# =====================================================
# 7. INITIALIZE EASYOCR
# =====================================================

print("Initializing EasyOCR...")

reader = easyocr.Reader(
    ['en'],
    gpu=False
)


# =====================================================
# 8. INITIALIZE DATABASE
# =====================================================

initialize_database()


# =====================================================
# 9. OPEN VIDEO
# =====================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(
        f"Unable to open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

frame_delay = 1 / fps

frame_number = 0

print("Starting number plate recognition...")


# =====================================================
# 10. MAIN VIDEO PROCESSING LOOP
# =====================================================

try:

    while True:

        start_time = time.perf_counter()

        ret, frame = cap.read()

        if not ret:
            print("Video processing completed.")
            break

        frame_number += 1

        # Run YOLO number plate detection
        results = plate_model(
            frame,
            conf=PLATE_DETECTION_CONFIDENCE,
            imgsz=640,
            verbose=False
        )

        for result in results:

            for box in result.boxes:

                # Get bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Keep coordinates inside frame
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                # Crop number plate
                plate_crop = frame[y1:y2, x1:x2]

                if plate_crop.size == 0:
                    continue

                detected_text = "Reading..."
                ocr_confidence = 0.0

                # Perform OCR every 5 frames
                if frame_number % OCR_INTERVAL == 0:

                    detected_text, ocr_confidence = recognize_plate(
                        plate_crop
                    )

                    if detected_text:

                        save_plate(
                            detected_text,
                            ocr_confidence,
                            frame_number
                        )

                # Determine bounding box color
                if ocr_confidence >= OCR_CONFIDENCE_THRESHOLD:
                    color = (0, 255, 0)
                else:
                    color = (0, 165, 255)

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Display recognized text
                if detected_text and detected_text != "Reading...":

                    label = (
                        f"{detected_text} "
                        f"({ocr_confidence:.0%})"
                    )

                else:
                    label = "Number Plate"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

        # Resize frame for display
        height, width = frame.shape[:2]

        scale = min(
            FRAME_WIDTH / width,
            FRAME_HEIGHT / height,
            1.0
        )

        if scale < 1.0:

            frame = cv2.resize(
                frame,
                (
                    int(width * scale),
                    int(height * scale)
                )
            )

        # Display video
        cv2.imshow(
            "Number Plate Recognition",
            frame
        )

        # Maintain original video FPS
        elapsed = time.perf_counter() - start_time

        remaining_time = frame_delay - elapsed

        if remaining_time > 0:
            time.sleep(remaining_time)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Processing stopped by user.")
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Video resources released.")
    print("Database location:", DB_PATH)
