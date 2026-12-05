"""Lane feature boundary."""

from traffic_detection.models import FeatureStatus


class LaneDetector:
    def status(self) -> FeatureStatus:
        return FeatureStatus(
            name="lane",
            status="planned",
            description="Requires camera-specific lane polygons or a segmentation model.",
        )
