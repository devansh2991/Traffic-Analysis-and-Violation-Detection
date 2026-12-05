"""Speed feature boundary.

Speed estimation needs camera calibration and a known scene distance. Keeping
that contract separate prevents uncalibrated pixels from being reported as km/h.
"""

from traffic_detection.models import FeatureStatus


class SpeedEstimator:
    def status(self) -> FeatureStatus:
        return FeatureStatus(
            name="speed",
            status="planned",
            description="Requires road calibration and a configured measurement zone.",
        )
