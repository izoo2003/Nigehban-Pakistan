"""Draw the counting line and the running totals."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.analytics.line import Point

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_LINE_COLOR = (0, 255, 255)


def draw_counting(
    image: NDArray[np.uint8],
    start: Point,
    end: Point,
    totals: Mapping[tuple[str, str], int],
    positive_direction: str,
    negative_direction: str,
) -> NDArray[np.uint8]:
    """Return a copy of `image` with the line and one row of totals per direction."""
    canvas = image.copy()
    p1 = (round(start[0]), round(start[1]))
    p2 = (round(end[0]), round(end[1]))
    cv2.line(canvas, p1, p2, _LINE_COLOR, 3, cv2.LINE_AA)
    cv2.circle(canvas, p1, 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(canvas, p2, 5, (0, 0, 255), -1, cv2.LINE_AA)
    for index, text in enumerate(_rows(totals, positive_direction, negative_direction)):
        _outlined_text(canvas, text, (10, 28 + index * 26))
    return canvas


def _rows(
    totals: Mapping[tuple[str, str], int],
    positive_direction: str,
    negative_direction: str,
) -> list[str]:
    rows: list[str] = []
    for direction in (positive_direction, negative_direction):
        parts = [
            f"{class_name} {count}"
            for (class_name, counted_direction), count in sorted(totals.items())
            if counted_direction == direction and count
        ]
        rows.append(f"{direction}: " + (", ".join(parts) if parts else "0"))
    return rows


def _outlined_text(canvas: NDArray[np.uint8], text: str, origin: tuple[int, int]) -> None:
    cv2.putText(canvas, text, origin, _FONT, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, _FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
