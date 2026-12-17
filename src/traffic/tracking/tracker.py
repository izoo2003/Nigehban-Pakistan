"""Give detections stable IDs across frames with ByteTrack."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from traffic.config import TrackingConfig
from traffic.detection.detector import Detection

logger = logging.getLogger(__name__)

# ByteTrackTracker measures its lost-track buffer in frames of a 30 FPS video.
_TRACKER_REFERENCE_FPS = 30.0


@dataclass(frozen=True)
class Track:
    track_id: int
    detection: Detection


def to_sv_detections(detections: Sequence[Detection]) -> sv.Detections:
    """Pack detections into the container the tracker expects.

    `class_name` rides along in `data` so it follows each box if the tracker
    reorders or drops boxes.
    """
    return sv.Detections(
        xyxy=np.array([d.xyxy for d in detections], dtype=np.float32).reshape(-1, 4),
        confidence=np.array([d.confidence for d in detections], dtype=np.float32),
        class_id=np.array([d.class_id for d in detections], dtype=int),
        data={"class_name": np.array([d.class_name for d in detections], dtype=object)},
    )


def from_sv_detections(tracked: sv.Detections) -> list[Track]:
    """Unpack tracker output, skipping boxes that have no confirmed ID yet (-1)."""
    if tracked.tracker_id is None or tracked.confidence is None or tracked.class_id is None:
        return []
    names = tracked.data["class_name"]
    return [
        Track(
            track_id=int(track_id),
            detection=Detection(
                xyxy=(float(x1), float(y1), float(x2), float(y2)),
                confidence=float(confidence),
                class_id=int(class_id),
                class_name=str(name),
            ),
        )
        for (x1, y1, x2, y2), confidence, class_id, track_id, name in zip(
            tracked.xyxy,
            tracked.confidence,
            tracked.class_id,
            tracked.tracker_id,
            names,
            strict=True,
        )
        if track_id >= 0
    ]


class VehicleTracker:
    """ByteTrack driven by real frame timestamps, so frame skipping is accounted for."""

    def __init__(self, config: TrackingConfig, fps: float) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        self._tracker = ByteTrackTracker(
            lost_track_buffer=round(config.lost_track_seconds * _TRACKER_REFERENCE_FPS),
            frame_rate=fps,
            track_activation_threshold=config.activation_confidence,
            minimum_consecutive_frames=config.min_consecutive_frames,
            minimum_iou_threshold=config.match_iou,
            high_conf_det_threshold=config.high_confidence,
        )
        logger.info(
            "ByteTrack at %.2f processed FPS, lost-track %.2f s, activation %.2f, "
            "high %.2f, match IoU %.2f, confirm after %d frames",
            fps,
            config.lost_track_seconds,
            config.activation_confidence,
            config.high_confidence,
            config.match_iou,
            config.min_consecutive_frames,
        )

    def update(self, detections: Sequence[Detection], timestamp_s: float) -> list[Track]:
        tracked = self._tracker.update(to_sv_detections(detections), timestamp=timestamp_s)
        return from_sv_detections(tracked)
