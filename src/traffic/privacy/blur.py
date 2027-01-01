"""Expand, clip, and blur face and plate boxes on a BGR frame."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

Box = tuple[float, float, float, float]


def expand_box(box: Box, scale: float) -> Box:
    """Grow a box around its center by `scale`."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError(f"box must have x2 >= x1 and y2 >= y1, got {box!r}")
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    half_w = (x2 - x1) * scale / 2
    half_h = (y2 - y1) * scale / 2
    return (center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h)


def clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Clip a box to the frame. Return None if nothing remains."""
    if width < 1 or height < 1:
        raise ValueError(f"frame size must be >= 1, got {width}x{height}")
    x1, y1, x2, y2 = box
    left = max(0, min(width, int(np.floor(x1))))
    top = max(0, min(height, int(np.floor(y1))))
    right = max(0, min(width, int(np.ceil(x2))))
    bottom = max(0, min(height, int(np.ceil(y2))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def box_area_fraction(box: Box, width: int, height: int) -> float:
    """Return the box area as a fraction of the frame."""
    if width < 1 or height < 1:
        raise ValueError(f"frame size must be >= 1, got {width}x{height}")
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return area / float(width * height)


def blur_boxes(
    image: NDArray[np.uint8],
    boxes: Sequence[Box],
    kernel: int,
    expand: float,
) -> NDArray[np.uint8]:
    """Return a copy of `image` with each box Gaussian-blurred."""
    if kernel < 3 or kernel % 2 == 0:
        raise ValueError(f"kernel must be an odd integer >= 3, got {kernel}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be HxWx3, got {image.shape}")
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for box in boxes:
        clipped = clip_box(expand_box(box, expand), width, height)
        if clipped is None:
            continue
        left, top, right, bottom = clipped
        roi = canvas[top:bottom, left:right]
        if roi.size == 0:
            continue
        canvas[top:bottom, left:right] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
    return canvas
