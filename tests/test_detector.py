"""Detector helpers that run without loading a model."""

from __future__ import annotations

import numpy as np
import pytest

from traffic.detection.detector import Detection, resolve_class_ids
from traffic.detection.draw import draw_detections, draw_eval_overlay

COCO_SUBSET = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def test_resolve_class_ids_keeps_requested_order() -> None:
    assert resolve_class_ids(COCO_SUBSET, ["bus", "car"]) == [5, 2]


def test_resolve_class_ids_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="rickshaw"):
        resolve_class_ids(COCO_SUBSET, ["car", "rickshaw"])


def test_draw_detections_returns_changed_copy() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    detection = Detection(
        xyxy=(10.0, 30.0, 60.0, 80.0), confidence=0.9, class_id=2, class_name="car"
    )

    drawn = draw_detections(image, [detection])

    assert drawn.shape == image.shape
    assert drawn.any()
    assert not image.any()


def test_draw_detections_with_no_detections_matches_input() -> None:
    image = np.full((40, 40, 3), 7, dtype=np.uint8)
    drawn = draw_detections(image, [])
    assert drawn is not image
    assert np.array_equal(drawn, image)


def test_draw_eval_overlay_returns_changed_copy() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    drawn = draw_eval_overlay(
        image,
        ground_truth=[((10.0, 10.0, 40.0, 40.0), "car")],
        predictions=[((12.0, 12.0, 42.0, 42.0), "van", 0.81)],
        highlight_gt=(10.0, 10.0, 40.0, 40.0),
        caption="#1 miss car (day)",
    )
    assert drawn.shape == image.shape
    assert drawn.any()
    assert not image.any()
