"""Drop detector boxes that match a configured background shape."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from traffic.config import DetectionConfig, EdgeBlobFilterConfig
from traffic.detection.detector import Detection

_EDGES = frozenset({"left", "right", "top", "bottom"})


def drop_edge_blobs(
    detections: Sequence[Detection],
    frame_width: int,
    frame_height: int,
    config: EdgeBlobFilterConfig,
) -> list[Detection]:
    """Return detections that are not large boxes stuck to the configured edge."""
    if not config.enabled:
        return list(detections)
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"frame size must be positive, got {frame_width}x{frame_height}"
        )
    return [
        detection
        for detection in detections
        if not _is_edge_blob(detection, frame_width, frame_height, config)
    ]


def apply_live_filters(
    detections: Sequence[Detection],
    image: NDArray[np.uint8],
    detection: DetectionConfig,
) -> list[Detection]:
    """Apply pipeline detection filters to one BGR frame."""
    height, width = image.shape[:2]
    return drop_edge_blobs(detections, width, height, detection.drop_edge_blobs)


def _is_edge_blob(
    detection: Detection,
    frame_width: int,
    frame_height: int,
    config: EdgeBlobFilterConfig,
) -> bool:
    x1, y1, x2, y2 = detection.xyxy
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_fraction = area / float(frame_width * frame_height)
    if area_fraction < config.min_area_fraction:
        return False
    if (y2 / float(frame_height)) < config.min_bottom_fraction:
        return False
    return _edge_gap_fraction(detection.xyxy, frame_width, frame_height, config.edge) <= (
        config.max_gap_fraction
    )


def _edge_gap_fraction(
    xyxy: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    edge: str,
) -> float:
    if edge not in _EDGES:
        raise ValueError(f"edge must be one of {sorted(_EDGES)}, got {edge!r}")
    x1, y1, x2, y2 = xyxy
    if edge == "left":
        return x1 / float(frame_width)
    if edge == "right":
        return (float(frame_width) - x2) / float(frame_width)
    if edge == "top":
        return y1 / float(frame_height)
    return (float(frame_height) - y2) / float(frame_height)
