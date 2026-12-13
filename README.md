# Traffic Analysis and Violation Detection

An AI-powered traffic monitoring system built using **Computer Vision, YOLO, OpenCV, and FastAPI** to detect traffic violations and analyze road activity through video streams.

The project aims to improve road safety by automating vehicle monitoring, detecting helmet-related violations, and providing a foundation for advanced traffic analytics.

## Overview

Traffic Analysis and Violation Detection is a modular computer-vision application designed to process live or recorded traffic footage, identify road users, and detect potential traffic violations.

The system uses deep-learning-based object detection to analyze traffic scenes and provides a web-based interface for monitoring detection results.

## Key Features

- **Helmet Detection:** Detects helmet compliance using a custom-trained YOLO model.
- **Real-Time Video Processing:** Processes recorded videos and supports live video streaming.
- **Object Detection:** Identifies relevant objects in traffic footage.
- **Violation Monitoring:** Provides a foundation for automated traffic violation identification.
- **Web Dashboard:** Browser-based interface for viewing detection results.
- **REST API:** FastAPI-powered backend for managing video processing and accessing system information.
- **Modular Architecture:** Designed to support additional traffic analysis capabilities.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Object Detection | YOLO (Ultralytics) |
| Deep Learning | PyTorch |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Testing | Pytest |

## Project Architecture

```text
Traffic-Analysis-and-Violation-Detection/
│
├── traffic_detection/
│   ├── api.py
│   ├── config.py
│   ├── models.py
│   ├── service.py
│   │
│   ├── detectors/
│   │   └── helmet.py
│   │
│   └── features/
│       ├── speed/
│       └── lane/
│
├── tests/
├── UI/
│   └── static/
│
├── Videos/
├── violation/
│   └── images/
│
├── runs/
├── main.py
├── requirements.txt
├── .env.example
└── README.md
```

## Current Development Status

| Feature | Status |
|---|---|
| YOLO-based Helmet Detection | Implemented |
| Video Processing | Implemented |
| FastAPI Backend | Implemented |
| Browser-based Dashboard | Implemented |
| Live Video Streaming | Implemented |
| Speed Violation Detection | Planned |
| Lane Detection | Planned |
| Advanced Traffic Analytics | Planned |
| Continual Learning Integration | Under Development |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/devansh2991/Traffic-Analysis-and-Violation-Detection.git
```

```bash
cd Traffic-Analysis-and-Violation-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Use `.env.example` as a reference and configure the required environment variables.

Ensure the trained YOLO model is available at the configured model path.

Default model path:

```text
runs/continual_learning/helmet_v3/weights/best.pt
```

### 5. Run the Application

```bash
python main.py
```

Open the dashboard in your browser:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Endpoint | Description |
|---|---|
| `/health` | Checks application health |
| `/features` | Returns available detection features |
| `/videos` | Provides video-related information |
| `/stats` | Returns detection statistics |
| `/video_feed` | Provides the video stream |

## Running Tests

Run the test suite using:

```bash
pytest -q
```

## Future Scope

The project is being developed with a modular architecture to support future enhancements, including:

- **Speed Estimation:** Estimate vehicle speed using camera calibration and known road distances.
- **Lane Detection:** Identify lane boundaries and monitor vehicle movement.
- **Advanced Violation Detection:** Extend automated monitoring to additional traffic violations.
- **Vehicle Tracking:** Integrate multi-object tracking for consistent vehicle identification across frames.
- **Continual Learning:** Adapt detection models to changing road environments and traffic conditions.
- **Analytics Dashboard:** Provide detailed traffic statistics and violation reports.

## Development Philosophy

The system follows a modular design approach, separating detection models, video processing, API services, and analytics features.

This architecture allows new capabilities to be integrated without restructuring the existing application.

## Visualization & Model Analysis

This section presents the visual outputs and analytical capabilities of the traffic detection system, including the monitoring dashboard, detection heatmaps, predicted values, and model training performance.

### 1. Traffic Monitoring Dashboard

The dashboard provides a centralized interface for monitoring traffic activity, viewing detection results, and tracking system statistics.

![Traffic Monitoring Dashboard](docs/images/Dashboard.png)

### 2. Detection Heatmap

The detection heatmap visualizes the spatial distribution of detected objects across video frames. It helps identify frequently occupied regions and understand traffic movement patterns.

![Detection Heatmap](docs/images/Heatmap.png)

### 3. Predicted Values

The prediction results demonstrate the model's output on traffic footage, including detected objects and their associated confidence scores.

![Predicted Values](docs/images/Predicted_values.png)

### 4. Model Fitting Curve

The fitting curve illustrates the model's training behavior and learning progression across epochs. It helps evaluate convergence and understand how the model performs during training and validation.

![Model Fitting Curve](docs/images/Fitting_curve.png)

These visualizations provide insights into the application's detection capabilities, spatial traffic patterns, prediction outputs, and model training behavior.

## Author

**Devansh Kushwah**

B.Tech – Computer Science and Engineering

GitHub: [@devansh2991](https://github.com/devansh2991)

---

*Developed as an academic and engineering project focused on applying artificial intelligence and computer vision to real-world traffic safety challenges.*
