"""Draw the counting line, lane zones, speed labels, wrong-way alerts, and totals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.analytics.line import Point
from traffic.analytics.speed import SpeedReading
from traffic.analytics.wrong_way import LaneZone
from traffic.detection.draw import draw_labeled_box
from traffic.tracking.draw import track_color
from traffic.tracking.tracker import Track

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_LINE_COLOR = (0, 255, 255)
_ALERT_COLOR = (0, 0, 255)
_LANE_FILL_COLORS = (
    (110, 140, 70),
    (70, 110, 150),
    (130, 85, 120),
)


def draw_lanes(
    image: NDArray[np.uint8],
    lanes: Sequence[LaneZone],
    direction_arrows: Sequence[tuple[Point, Point]] | None = None,
) -> NDArray[np.uint8]:
    """Return a copy of `image` with translucent lane polygons and optional arrows."""
    canvas = image.copy()
    if not lanes:
        return canvas
    overlay = canvas.copy()
    for idx, lane in enumerate(lanes):
        pts = np.array(
            [(round(x), round(y)) for x, y in lane.polygon], dtype=np.int32
        ).reshape((-1, 1, 2))
        color = _LANE_FILL_COLORS[idx % len(_LANE_FILL_COLORS)]
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0, dst=canvas)

    if direction_arrows is not None:
        for lane, (start, end) in zip(lanes, direction_arrows, strict=True):
            p1 = (round(start[0]), round(start[1]))
            p2 = (round(end[0]), round(end[1]))
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 4:
                cv2.arrowedLine(
                    canvas, p1, p2, (210, 240, 210), 2, cv2.LINE_AA, tipLength=0.35
                )
                _outlined_text(canvas, lane.name, (p1[0] - 20, p1[1] - 8), scale=0.45)
    return canvas


def draw_phase2_tracks(
    image: NDArray[np.uint8],
    tracks: Sequence[Track],
    speeds: Mapping[int, SpeedReading],
    wrong_way_ids: set[int],
) -> NDArray[np.uint8]:
    """Return a copy of `image` with track boxes, smoothed speed (km/h), and wrong-way alerts."""
    canvas = image.copy()
    for track in tracks:
        det = track.detection
        reading = speeds.get(track.track_id)
        speed_part = f" {reading.speed_kmh:.0f}km/h" if reading is not None else ""
        is_wrong = track.track_id in wrong_way_ids
        alert_part = " WRONG WAY" if is_wrong else ""
        label = f"#{track.track_id} {det.class_name}{speed_part}{alert_part}"
        color = _ALERT_COLOR if is_wrong else track_color(track.track_id)
        draw_labeled_box(canvas, det.xyxy, label, color)
    return canvas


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


def _outlined_text(
    canvas: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    scale: float = 0.7,
) -> None:
    cv2.putText(canvas, text, origin, _FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, _FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
