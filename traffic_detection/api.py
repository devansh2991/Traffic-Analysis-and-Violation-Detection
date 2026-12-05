"""FastAPI application for traffic safety detection."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from traffic_detection.config import settings
from traffic_detection.service import DetectionService


settings.ensure_directories()
service = DetectionService(settings)
app = FastAPI(title="Traffic Safety Detection", version="0.1.0")
static_dir = settings.project_root / "UI" / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    index = static_dir / "index.html"
    if index.exists():
        return index.read_text(encoding="utf-8")
    return "<h1>Traffic Safety Detection API</h1>"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "traffic-safety-detection"}


@app.get("/features")
def features() -> dict[str, list[dict[str, str]]]:
    return {"features": service.features()}


@app.get("/videos")
def videos() -> dict[str, list[str]]:
    return {"videos": service.list_videos()}


@app.post("/start/{filename:path}")
def start(filename: str) -> dict[str, object]:
    try:
        service.start(filename)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"status": "started", "video": filename, "fps": service.stats()["fps"]}


@app.post("/stop")
def stop() -> dict[str, str]:
    service.stop()
    return {"status": "stopped"}


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    return StreamingResponse(service.frame_stream(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats() -> dict[str, object]:
    return service.stats()
