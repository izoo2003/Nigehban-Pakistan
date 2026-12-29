"""Draw detections onto frames for visual checks."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.detection.compare import Box
from traffic.detection.detector import Detection

GT_BOX_COLOR: tuple[int, int, int] = (40, 180, 40)
PRED_BOX_COLOR: tuple[int, int, int] = (40, 40, 220)
HIGHLIGHT_BOX_COLOR: tuple[int, int, int] = (0, 165, 255)

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
)


def class_color(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[class_id % len(_PALETTE)]


def draw_detections(
    image: NDArray[np.uint8], detections: Sequence[Detection]
) -> NDArray[np.uint8]:
    """Return a copy of `image` with a box and label for each detection."""
    canvas = image.copy()
    for detection in detections:
        label = f"{detection.class_name} {detection.confidence:.2f}"
        draw_labeled_box(canvas, detection.xyxy, label, class_color(detection.class_id))
    return canvas


def draw_labeled_box(
    canvas: NDArray[np.uint8],
    xyxy: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a box with a filled label tab above it, in place."""
    x1, y1, x2, y2 = (round(value) for value in xyxy)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(y1 - text_h - baseline, 0)
    cv2.rectangle(canvas, (x1, top), (x1 + text_w, top + text_h + baseline), color, -1)
    cv2.putText(
        canvas,
        label,
        (x1, top + text_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_eval_overlay(
    image: NDArray[np.uint8],
    ground_truth: Sequence[tuple[Box, str]],
    predictions: Sequence[tuple[Box, str, float]],
    highlight_gt: Box | None = None,
    highlight_pred: Box | None = None,
    caption: str = "",
) -> NDArray[np.uint8]:
    """Draw GT (green), predictions (red), and the ranked failure in orange."""
    canvas = image.copy()
    for xyxy, class_name in ground_truth:
        color = HIGHLIGHT_BOX_COLOR if highlight_gt == xyxy else GT_BOX_COLOR
        draw_labeled_box(canvas, xyxy, f"GT {class_name}", color)
    for xyxy, class_name, confidence in predictions:
        color = HIGHLIGHT_BOX_COLOR if highlight_pred == xyxy else PRED_BOX_COLOR
        draw_labeled_box(canvas, xyxy, f"{class_name} {confidence:.2f}", color)
    if caption:
        cv2.putText(
            canvas,
            caption,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas
