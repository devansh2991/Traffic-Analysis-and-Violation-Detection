"""Application configuration resolved relative to the repository root."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Environment variables override repository defaults."""

    project_root: Path = PROJECT_ROOT
    model_path: Path = PROJECT_ROOT / "runs" / "continual_learning" / "helmet_v3" / "weights" / "best.pt"
    video_dir: Path = PROJECT_ROOT / "Videos"
    violation_dir: Path = PROJECT_ROOT / "violation" / "images"
    confidence: float = 0.25
    image_size: int = 640
    device: str = "0"
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_environment(cls) -> "Settings":
        """Build settings without requiring a machine-specific absolute path."""
        return cls(
            model_path=Path(os.getenv("HELMET_MODEL_PATH", str(cls.model_path))),
            video_dir=Path(os.getenv("VIDEO_DIR", str(cls.video_dir))),
            violation_dir=Path(os.getenv("VIOLATION_DIR", str(cls.violation_dir))),
            confidence=float(os.getenv("DETECTION_CONFIDENCE", cls.confidence)),
            image_size=int(os.getenv("DETECTION_IMAGE_SIZE", cls.image_size)),
            device=os.getenv("DETECTION_DEVICE", cls.device),
            host=os.getenv("APP_HOST", cls.host),
            port=int(os.getenv("APP_PORT", cls.port)),
        )

    def ensure_directories(self) -> None:
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.violation_dir.mkdir(parents=True, exist_ok=True)


settings = Settings.from_environment()
