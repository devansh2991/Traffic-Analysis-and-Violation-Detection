"""Thread-safe video processing service used by the web API."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from traffic_detection.config import Settings
from traffic_detection.detectors.helmet import HelmetDetector
from traffic_detection.features.lane import LaneDetector
from traffic_detection.features.speed import SpeedEstimator
from traffic_detection.models import Detection


class DetectionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._capture: cv2.VideoCapture | None = None
        self._worker: threading.Thread | None = None
        self._running = False
        self._finished = False
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._annotated: np.ndarray | None = None
        self._detections: list[Detection] = []
        self._video: str | None = None
        self._fps = 30.0
        self._helmet_count = 0
        self._no_helmet_count = 0
        self._detector: HelmetDetector | None = None

    def list_videos(self) -> list[str]:
        if not self.settings.video_dir.exists():
            return []
        extensions = {".mp4", ".avi", ".mkv", ".mov"}
        return sorted(path.name for path in self.settings.video_dir.iterdir() if path.suffix.lower() in extensions)

    def start(self, filename: str) -> None:
        if Path(filename).name != filename:
            raise ValueError("Only a filename inside VIDEO_DIR is allowed")
        path = self.settings.video_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {filename}")

        self.stop()
        if self._detector is None:
            self._detector = HelmetDetector(self.settings)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open video: {filename}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        with self._lock:
            self._capture = capture
            self._fps = fps if fps > 0 else 30.0
            self._video = filename
            self._finished = False
            self._frame = None
            self._annotated = None
            self._detections = []
            self._frame_id = 0
            self._helmet_count = 0
            self._no_helmet_count = 0
            self._running = True
        self._worker = threading.Thread(target=self._process, name="detection-worker", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            capture = self._capture
            self._capture = None
        if capture is not None:
            capture.release()
        worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1.0)
        self._worker = None

    def _process(self) -> None:
        while True:
            with self._lock:
                if not self._running or self._capture is None:
                    return
                capture = self._capture
            success, frame = capture.read()
            if not success:
                with self._lock:
                    self._finished = True
                    self._running = False
                return
            detections = self._detector.detect(frame) if self._detector else []
            annotated, helmet_count, no_helmet_count = self._annotate(frame, detections)
            with self._lock:
                self._frame = frame
                self._annotated = annotated
                self._detections = detections
                self._frame_id += 1
                self._helmet_count = helmet_count
                self._no_helmet_count = no_helmet_count
            time.sleep(0)

    @staticmethod
    def _annotate(frame: np.ndarray, detections: list[Detection]) -> tuple[np.ndarray, int, int]:
        annotated = frame.copy()
        helmet_count = 0
        no_helmet_count = 0
        for detection in detections:
            without_helmet = "without" in detection.label.lower() or "no helmet" in detection.label.lower()
            color = (0, 0, 255) if without_helmet else (0, 200, 0)
            no_helmet_count += int(without_helmet)
            helmet_count += int(not without_helmet)
            cv2.rectangle(annotated, (detection.x1, detection.y1), (detection.x2, detection.y2), color, 2)
            label = f"{detection.label} {detection.confidence:.2f}"
            cv2.putText(annotated, label, (detection.x1, max(25, detection.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        return annotated, helmet_count, no_helmet_count

    def frame_stream(self) -> Iterator[bytes]:
        last_frame_id = -1
        while True:
            with self._lock:
                frame = self._annotated.copy() if self._annotated is not None else None
                frame_id = self._frame_id
                active = self._running
                finished = self._finished
            if frame is None or frame_id == last_frame_id:
                if not active and finished:
                    return
                time.sleep(0.01)
                continue
            success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if success:
                last_frame_id = frame_id
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"

    def stats(self) -> dict[str, object]:
        with self._lock:
            return {
                "helmet": self._helmet_count,
                "no_helmet": self._no_helmet_count,
                "total": self._helmet_count + self._no_helmet_count,
                "running": self._running,
                "finished": self._finished,
                "video": self._video,
                "fps": round(self._fps, 2),
            }

    def features(self) -> list[dict[str, str]]:
        return [SpeedEstimator().status().to_dict(), LaneDetector().status().to_dict()]
