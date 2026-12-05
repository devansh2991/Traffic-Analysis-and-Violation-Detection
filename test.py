from ultralytics import YOLO


def main():
    model = YOLO("./Yolo-Weights/yolo11l.pt")

    # Train
    model.train(
        data="./data.yaml",
        epochs=100,
        imgsz=640,
        batch=4,
        workers=0,
        device=0,
        project="runs/detect",
        name="traffic_model_v11-2"
    )


if __name__ == "__main__":
    main()