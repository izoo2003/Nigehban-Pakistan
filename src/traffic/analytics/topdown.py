"""Bird's-eye top-down plot of projected vehicle trajectories in road meters."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.analytics.line import Point
from traffic.tracking.draw import track_color

_BG_COLOR = (28, 30, 34)
_GRID_COLOR = (52, 56, 64)
_AXIS_COLOR = (120, 128, 140)
_TEXT_COLOR = (235, 238, 242)
_QUAD_COLOR = (0, 220, 255)
_LINE_COLOR = (255, 210, 60)
_LANE_COLORS = (
    (75, 90, 55),
    (55, 75, 100),
    (90, 65, 85),
)


@dataclass(frozen=True)
class TopDownLane:
    """A lane polygon projected into road meters, with its allowed heading vector."""

    name: str
    polygon_m: tuple[Point, ...]
    allowed_direction: Point


def render_topdown_plot(
    trajectories: Mapping[int, Sequence[Point]],
    *,
    calibration_quad_m: Sequence[Point] | None = None,
    lanes: Sequence[TopDownLane] = (),
    counting_line_m: tuple[Point, Point] | None = None,
    wrong_way_ids: set[int] | None = None,
    track_labels: Mapping[int, str] | None = None,
    canvas_size: tuple[int, int] = (960, 540),
    x_bounds_m: tuple[float, float] | None = None,
    y_bounds_m: tuple[float, float] | None = None,
    title: str = "Top-Down Road Projection (meters)",
) -> NDArray[np.uint8]:
    """Render a bird's-eye OpenCV image of metric road trajectories.

    All coordinates are in road-plane meters: +X runs rightward along the road,
    +Y runs downward on the canvas (far curb at top, near curb at bottom).
    """
    width, height = canvas_size
    if width < 200 or height < 150:
        raise ValueError(f"canvas_size too small: {canvas_size}")

    canvas: NDArray[np.uint8] = np.full((height, width, 3), _BG_COLOR, dtype=np.uint8)
    margin_left, margin_right, margin_top, margin_bottom = 64, 28, 48, 48
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    min_x, max_x, min_y, max_y = _compute_bounds(
        trajectories,
        calibration_quad_m=calibration_quad_m,
        lanes=lanes,
        counting_line_m=counting_line_m,
        x_bounds_m=x_bounds_m,
        y_bounds_m=y_bounds_m,
    )
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    scale = min(plot_w / span_x, plot_h / span_y)
    pad_x = margin_left + (plot_w - span_x * scale) / 2.0
    pad_y = margin_top + (plot_h - span_y * scale) / 2.0

    def to_canvas(point: Point) -> tuple[int, int]:
        cx = pad_x + (point[0] - min_x) * scale
        cy = pad_y + (point[1] - min_y) * scale
        return round(cx), round(cy)

    _draw_lanes(canvas, lanes, to_canvas)
    _draw_grid(canvas, min_x, max_x, min_y, max_y, to_canvas)

    if calibration_quad_m is not None and len(calibration_quad_m) >= 3:
        pts = np.array([to_canvas(p) for p in calibration_quad_m], dtype=np.int32).reshape(
            (-1, 1, 2)
        )
        cv2.polylines(canvas, [pts], True, _QUAD_COLOR, 2, cv2.LINE_AA)

    if counting_line_m is not None:
        c1 = to_canvas(counting_line_m[0])
        c2 = to_canvas(counting_line_m[1])
        cv2.line(canvas, c1, c2, _LINE_COLOR, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "count line",
            (c1[0] + 6, max(margin_top + 14, c1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            _LINE_COLOR,
            1,
            cv2.LINE_AA,
        )

    flagged = wrong_way_ids or set()
    labels = track_labels or {}
    for track_id, points in sorted(trajectories.items()):
        clipped = [
            pt
            for pt in points
            if (min_x - 2.0) <= pt[0] <= (max_x + 2.0)
            and (min_y - 2.0) <= pt[1] <= (max_y + 2.0)
        ]
        if not clipped:
            continue
        color = (0, 60, 255) if track_id in flagged else track_color(track_id)
        thickness = 3 if track_id in flagged else 2
        pixel_pts = [to_canvas(pt) for pt in clipped]
        if len(pixel_pts) >= 2:
            arr = np.array(pixel_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [arr], False, color, thickness, cv2.LINE_AA)
            cv2.arrowedLine(
                canvas,
                pixel_pts[-2],
                pixel_pts[-1],
                color,
                thickness,
                cv2.LINE_AA,
                tipLength=0.35,
            )
        cv2.circle(canvas, pixel_pts[0], 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, pixel_pts[-1], 4, color, -1, cv2.LINE_AA)

        tag = labels.get(track_id, f"#{track_id}")
        cv2.putText(
            canvas,
            tag,
            (pixel_pts[-1][0] + 6, pixel_pts[-1][1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        title,
        (margin_left, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        _TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Tracks plotted: {len(trajectories)}",
        (width - 180, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _AXIS_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "X along road (m)",
        (width // 2 - 60, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _AXIS_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Y (m)",
        (8, margin_top + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _AXIS_COLOR,
        1,
        cv2.LINE_AA,
    )
    return canvas


def _compute_bounds(
    trajectories: Mapping[int, Sequence[Point]],
    *,
    calibration_quad_m: Sequence[Point] | None,
    lanes: Sequence[TopDownLane],
    counting_line_m: tuple[Point, Point] | None,
    x_bounds_m: tuple[float, float] | None,
    y_bounds_m: tuple[float, float] | None,
) -> tuple[float, float, float, float]:
    base_points: list[Point] = []
    if calibration_quad_m is not None:
        base_points.extend(calibration_quad_m)
    for lane in lanes:
        base_points.extend(lane.polygon_m)
    if counting_line_m is not None:
        base_points.extend(counting_line_m)

    if base_points:
        bx = [p[0] for p in base_points]
        by = [p[1] for p in base_points]
        pad = 2.0
        min_x, max_x = min(bx) - pad, max(bx) + pad
        min_y, max_y = min(by) - pad, max(by) + pad
    else:
        all_pts = [p for seq in trajectories.values() for p in seq]
        if not all_pts:
            min_x, max_x, min_y, max_y = -2.0, 10.0, -2.0, 10.0
        else:
            tx = [p[0] for p in all_pts]
            ty = [p[1] for p in all_pts]
            min_x, max_x = min(tx) - 1.0, max(tx) + 1.0
            min_y, max_y = min(ty) - 1.0, max(ty) + 1.0

    if x_bounds_m is not None:
        min_x, max_x = x_bounds_m
    if y_bounds_m is not None:
        min_y, max_y = y_bounds_m
    return min_x, max_x, min_y, max_y


def _draw_lanes(
    canvas: NDArray[np.uint8],
    lanes: Sequence[TopDownLane],
    to_canvas: Callable[[Point], tuple[int, int]],
) -> None:
    if not lanes:
        return
    overlay = canvas.copy()
    for idx, lane in enumerate(lanes):
        if len(lane.polygon_m) < 3:
            continue
        color = _LANE_COLORS[idx % len(_LANE_COLORS)]
        pts = np.array([to_canvas(p) for p in lane.polygon_m], dtype=np.int32).reshape(
            (-1, 1, 2)
        )
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], True, (140, 150, 165), 1, cv2.LINE_AA)

        cx = sum(p[0] for p in lane.polygon_m) / len(lane.polygon_m)
        cy = sum(p[1] for p in lane.polygon_m) / len(lane.polygon_m)
        dx, dy = lane.allowed_direction
        norm = math.hypot(dx, dy)
        if norm > 0:
            ux, uy = dx / norm, dy / norm
            start = to_canvas((cx - ux * 1.2, cy - uy * 1.2))
            end = to_canvas((cx + ux * 1.2, cy + uy * 1.2))
            cv2.arrowedLine(
                canvas, start, end, (180, 220, 180), 2, cv2.LINE_AA, tipLength=0.3
            )
            cv2.putText(
                canvas,
                lane.name,
                (start[0] - 20, start[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 220, 200),
                1,
                cv2.LINE_AA,
            )
    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, dst=canvas)


def _draw_grid(
    canvas: NDArray[np.uint8],
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    to_canvas: Callable[[Point], tuple[int, int]],
) -> None:
    x_start = math.floor(min_x)
    x_end = math.ceil(max_x)
    y_start = math.floor(min_y)
    y_end = math.ceil(max_y)
    x_step = 2 if (x_end - x_start) > 16 else 1
    y_step = 2 if (y_end - y_start) > 14 else 1

    for xv in range(x_start, x_end + 1, x_step):
        p1 = to_canvas((float(xv), min_y))
        p2 = to_canvas((float(xv), max_y))
        cv2.line(canvas, p1, p2, _GRID_COLOR, 1)
        if xv % (x_step * 2) == 0:
            cv2.putText(
                canvas,
                f"{xv}m",
                (p2[0] - 10, p2[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                _AXIS_COLOR,
                1,
                cv2.LINE_AA,
            )

    for yv in range(y_start, y_end + 1, y_step):
        p1 = to_canvas((min_x, float(yv)))
        p2 = to_canvas((max_x, float(yv)))
        cv2.line(canvas, p1, p2, _GRID_COLOR, 1)
        if yv % (y_step * 2) == 0:
            cv2.putText(
                canvas,
                f"{yv}m",
                (p1[0] - 42, p1[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                _AXIS_COLOR,
                1,
                cv2.LINE_AA,
            )
