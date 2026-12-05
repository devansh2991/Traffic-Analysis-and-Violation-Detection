<<<<<<< HEAD
# Traffic Safety Detection

A modular computer-vision application for helmet compliance monitoring, designed to grow into speed and lane analytics.

## Current status

- **Helmet detection:** implemented with an Ultralytics YOLO model.
- **Speed detection:** planned; requires camera calibration and known scene distance.
- **Lane detection:** planned; requires lane polygons or a lane-segmentation model.
- **Web API and live stream:** implemented with FastAPI and the existing browser UI.

## Project layout

```text
traffic_detection/
  api.py                 FastAPI routes and application setup
  config.py              Environment-driven settings and paths
  models.py              Shared detection and feature status models
  service.py             Video lifecycle, inference, annotation, and stats
  detectors/helmet.py    YOLO adapter for helmet detections
  features/              Extension boundaries for speed and lane analytics
tests/                   Fast, model-free tests
UI/static/               Browser frontend assets
Videos/                  Local video inputs
violation/images/        Saved violation images
runs/                    Trained model artifacts
```

## Setup

Use Python 3.11 or newer, create a virtual environment, and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy the values from `.env.example` into your shell environment or deployment configuration. The default model is `runs/continual_learning/helmet_v3/weights/best.pt`.

## Run

From the repository root:

```powershell
python main.py
```

Open `http://127.0.0.1:8000`. The API also provides `/health`, `/features`, `/videos`, `/stats`, and `/video_feed`.

For CPU-only systems, set `DETECTION_DEVICE=cpu`. Do not commit large model weights, generated videos, violation images, or databases to source control; keep those in local storage or an artifact store.

## Test

```powershell
pytest -q
```

Training and dataset inspection scripts remain at the repository root for now. New runtime features should be added under `traffic_detection/features` and exposed through the service rather than creating another standalone script.
=======
# Traffic-Analysis-and-Violation-Detection
>>>>>>> e73faca7fe68758d4d2cbdffaf93454a78d8d26a
