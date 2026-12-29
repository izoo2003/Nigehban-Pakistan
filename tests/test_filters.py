"""Edge-blob filter tests that need no model or video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from traffic.config import DetectionConfig, EdgeBlobFilterConfig
from traffic.detection.detector import Detection
from traffic.detection.filters import apply_live_filters, drop_edge_blobs

FRAME_W = 960
FRAME_H = 540


def _filter(
    *,
    enabled: bool = True,
    edge: str = "left",
    max_gap_fraction: float = 0.02,
    min_bottom_fraction: float = 0.92,
    min_area_fraction: float = 0.10,
) -> EdgeBlobFilterConfig:
    return EdgeBlobFilterConfig(
        enabled=enabled,
        edge=edge,
        max_gap_fraction=max_gap_fraction,
        min_bottom_fraction=min_bottom_fraction,
        min_area_fraction=min_area_fraction,
    )


def _box(
    xyxy: tuple[float, float, float, float], class_name: str = "qingqi"
) -> Detection:
    return Detection(xyxy=xyxy, confidence=0.4, class_id=5, class_name=class_name)


def test_drops_large_left_bottom_pole_box() -> None:
    pole = _box((0.0, 277.0, 275.0, 538.0))
    kept = drop_edge_blobs([pole], FRAME_W, FRAME_H, _filter())
    assert kept == []


def test_keeps_small_vehicle_touching_left_edge() -> None:
    vehicle = _box((0.4, 154.7, 96.9, 259.9))
    kept = drop_edge_blobs([vehicle], FRAME_W, FRAME_H, _filter())
    assert kept == [vehicle]


def test_keeps_large_box_away_from_left_edge() -> None:
    qingqi = _box((181.6, 252.2, 544.1, 537.8))
    kept = drop_edge_blobs([qingqi], FRAME_W, FRAME_H, _filter())
    assert kept == [qingqi]


def test_disabled_filter_keeps_pole_box() -> None:
    pole = _box((0.0, 277.0, 275.0, 538.0), "truck")
    kept = drop_edge_blobs([pole], FRAME_W, FRAME_H, _filter(enabled=False))
    assert kept == [pole]


def test_apply_live_filters_uses_image_size() -> None:
    image = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    pole = _box((0.0, 10.0, 327.0, 535.0), "truck")
    vehicle = _box((400.0, 200.0, 480.0, 320.0), "car")
    detection = DetectionConfig(
        weights=Path(__file__),
        classes=("car", "qingqi", "truck"),
        confidence=0.25,
        imgsz=640,
        device="cpu",
        drop_edge_blobs=_filter(),
    )
    kept = apply_live_filters([pole, vehicle], image, detection)
    assert kept == [vehicle]


def test_rejects_non_positive_frame_size() -> None:
    with pytest.raises(ValueError, match="frame size"):
        drop_edge_blobs([], 0, FRAME_H, _filter())
