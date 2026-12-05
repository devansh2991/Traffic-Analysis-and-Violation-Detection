"""YOLO-based helmet detector."""

from __future__ import annotations

from typing import Any

from traffic_detection.config import Settings
from traffic_detection.models import Detection


class HelmetDetector:
    """Translate Ultralytics results into application-owned detections."""

    def __init__(self, settings: Settings) -> None:
        from ultralytics import YOLO

        if not settings.model_path.exists():
            raise FileNotFoundError(
                f"Helmet model not found: {settings.model_path}. "
                "Set HELMET_MODEL_PATH to a trained .pt file."
            )
        self._settings = settings
        self._model = YOLO(str(settings.model_path))

    def detect(self, frame: Any) -> list[Detection]:
        results = self._model(
            frame,
            conf=self._settings.confidence,
            imgsz=self._settings.image_size,
            device=self._settings.device,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0])
                detections.append(
                    Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=float(box.conf[0]),
                        class_id=class_id,
                        label=str(self._model.names[class_id]),
                        track_id=int(box.id[0]) if box.id is not None else None,
                    )
                )
        return detections
