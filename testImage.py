from ultralytics import YOLO
import cv2

model = YOLO(
    r"runs\continual_learning\helmet_v3\weights\best.pt"
)

image_path = r"Images\5.png"

image = cv2.imread(image_path)

results = model(
    image,
    conf=0.25,
    verbose=False
)

for box in results[0].boxes:

    cls = int(box.cls[0])
    conf = float(box.conf[0])

    print(
        model.names[cls],
        f"{conf:.2f}"
    )

annotated = results[0].plot()

cv2.imshow("Helmet Detection", annotated)

cv2.waitKey(0)
cv2.destroyAllWindows()