"""Road-plane homography: project image pixels to real-world meters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.analytics.line import Point, anchor, side, to_pixels
from traffic.analytics.wrong_way import point_in_polygon

_MIN_DETERMINANT = 1e-10
_MIN_TRIANGLE_AREA = 1e-6


@dataclass(frozen=True)
class DistanceCheck:
    """Comparison of a projected road distance against a known ground-truth length."""

    measured_m: float
    expected_m: float
    abs_error_m: float
    rel_error_pct: float

    def within_tolerance(self, max_error_pct: float = 10.0) -> bool:
        return self.rel_error_pct <= max_error_pct


class Homography:
    """Projective transform between image pixels and a flat road plane (meters)."""

    def __init__(
        self,
        image_points: Sequence[Point],
        world_points_m: Sequence[Point],
    ) -> None:
        if len(image_points) != 4:
            raise ValueError(f"Homography requires 4 image points, got {len(image_points)}")
        if len(world_points_m) != 4:
            raise ValueError(
                f"Homography requires 4 world points, got {len(world_points_m)}"
            )
        _ensure_non_degenerate(image_points, "image_points")
        _ensure_non_degenerate(world_points_m, "world_points_m")

        src = np.array(image_points, dtype=np.float32)
        dst = np.array(world_points_m, dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        if abs(float(np.linalg.det(matrix))) < _MIN_DETERMINANT:
            raise ValueError("Homography matrix is singular; check calibration points")

        self._image_points = tuple((float(x), float(y)) for x, y in image_points)
        self._world_points = tuple((float(x), float(y)) for x, y in world_points_m)
        self._matrix: NDArray[np.float64] = matrix
        self._inverse: NDArray[np.float64] = np.linalg.inv(matrix)

    @classmethod
    def from_normalized(
        cls,
        image_points: Sequence[Point],
        world_points_m: Sequence[Point],
        width: int,
        height: int,
    ) -> Homography:
        """Build a homography from normalized `[0, 1]` frame coordinates."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Frame dimensions must be positive, got {width}x{height}")
        pixel_points = [to_pixels(point, width, height) for point in image_points]
        return cls(pixel_points, world_points_m)

    @property
    def image_points(self) -> tuple[Point, ...]:
        return self._image_points

    @property
    def world_points_m(self) -> tuple[Point, ...]:
        return self._world_points

    @property
    def matrix(self) -> NDArray[np.float64]:
        return self._matrix.copy()

    def contains_image_point(self, point: Point) -> bool:
        """True when `point` lies inside or on the calibrated image quad."""
        return point_in_polygon(point, self._image_points)

    def image_to_world(self, point: Point) -> Point:
        """Map one image pixel `(x, y)` to road coordinates `(x_m, y_m)`."""
        return _apply(self._matrix, point)

    def world_to_image(self, point: Point) -> Point:
        """Map one road coordinate `(x_m, y_m)` back to image pixel `(x, y)`."""
        return _apply(self._inverse, point)

    def project_points(self, points: Sequence[Point]) -> list[Point]:
        """Map a sequence of image pixel points to road coordinates in meters."""
        return [self.image_to_world(point) for point in points]

    def project_box(self, xyxy: tuple[float, float, float, float]) -> Point:
        """Map a detection box's bottom-center anchor to road meters."""
        return self.image_to_world(anchor(xyxy))

    def distance_m(self, first_img: Point, second_img: Point) -> float:
        """Euclidean distance in meters between two image points on the road plane."""
        a = self.image_to_world(first_img)
        b = self.image_to_world(second_img)
        return math.hypot(b[0] - a[0], b[1] - a[1])

    def verify_distance(
        self, first_img: Point, second_img: Point, expected_m: float
    ) -> DistanceCheck:
        """Compare the projected distance between two image points against a known length."""
        if expected_m <= 0:
            raise ValueError(f"expected_m must be > 0, got {expected_m!r}")
        measured = self.distance_m(first_img, second_img)
        abs_error = abs(measured - expected_m)
        rel_error_pct = (abs_error / expected_m) * 100.0
        return DistanceCheck(
            measured_m=measured,
            expected_m=float(expected_m),
            abs_error_m=abs_error,
            rel_error_pct=rel_error_pct,
        )


def draw_calibration_overlay(
    image: NDArray[np.uint8],
    homography: Homography,
    reference_segment: tuple[Point, Point] | None = None,
    check: DistanceCheck | None = None,
    grid_step_m: float = 1.0,
) -> NDArray[np.uint8]:
    """Return a copy of `image` with the calibration quad, metric grid, and check segment."""
    canvas = image.copy()
    xs = [pt[0] for pt in homography.world_points_m]
    ys = [pt[1] for pt in homography.world_points_m]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    if grid_step_m > 0:
        x_val = min_x
        while x_val <= max_x + 1e-6:
            p1 = _round_point(homography.world_to_image((x_val, min_y)))
            p2 = _round_point(homography.world_to_image((x_val, max_y)))
            cv2.line(canvas, p1, p2, (255, 220, 0), 1, cv2.LINE_AA)
            x_val += grid_step_m
        y_val = min_y
        while y_val <= max_y + 1e-6:
            p1 = _round_point(homography.world_to_image((min_x, y_val)))
            p2 = _round_point(homography.world_to_image((max_x, y_val)))
            cv2.line(canvas, p1, p2, (255, 220, 0), 1, cv2.LINE_AA)
            y_val += grid_step_m

    quad = np.array(
        [_round_point(pt) for pt in homography.image_points], dtype=np.int32
    ).reshape((-1, 1, 2))
    cv2.polylines(canvas, [quad], True, (0, 255, 255), 2, cv2.LINE_AA)

    for idx, (img_pt, world_pt) in enumerate(
        zip(homography.image_points, homography.world_points_m, strict=True), start=1
    ):
        center = _round_point(img_pt)
        cv2.circle(canvas, center, 6, (0, 255, 0), -1, cv2.LINE_AA)
        label = f"P{idx} ({world_pt[0]:.1f}m, {world_pt[1]:.1f}m)"
        _outlined_text(canvas, label, (center[0] + 8, center[1] - 6), scale=0.5)

    if reference_segment is not None:
        r1 = _round_point(reference_segment[0])
        r2 = _round_point(reference_segment[1])
        cv2.line(canvas, r1, r2, (0, 80, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, r1, 5, (0, 80, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, r2, 5, (0, 80, 255), -1, cv2.LINE_AA)
        if check is not None:
            status = "PASS" if check.within_tolerance() else "FAIL"
            text = (
                f"Ref check: {check.measured_m:.2f}m vs {check.expected_m:.2f}m "
                f"({check.rel_error_pct:.1f}% err) [{status}]"
            )
            _outlined_text(canvas, text, (12, 30), scale=0.65)

    return canvas


def _apply(matrix: NDArray[np.float64], point: Point) -> Point:
    x, y = float(point[0]), float(point[1])
    w = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    if abs(float(w)) < _MIN_DETERMINANT:
        raise ValueError(f"Point {point!r} projects to infinity (w={w:.3e})")
    px = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / w
    py = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / w
    return float(px), float(py)


def _ensure_non_degenerate(points: Sequence[Point], label: str) -> None:
    """Reject quads where any three points are collinear."""
    triples = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    for i, j, k in triples:
        twice_area = abs(side(points[i], points[j], points[k]))
        if twice_area < _MIN_TRIANGLE_AREA:
            raise ValueError(
                f"{label} contains collinear or duplicate points at indices ({i}, {j}, {k})"
            )


def _round_point(point: Point) -> tuple[int, int]:
    return round(point[0]), round(point[1])


def _outlined_text(
    canvas: NDArray[np.uint8], text: str, origin: tuple[int, int], scale: float
) -> None:
    cv2.putText(
        canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
