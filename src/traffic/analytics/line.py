"""Counting-line geometry.

Points are `(x, y)` in one coordinate space: pixels at runtime, or any
unit the tests pick. Nothing here knows about frames or models.
"""

from __future__ import annotations

Point = tuple[float, float]


def anchor(xyxy: tuple[float, float, float, float]) -> Point:
    """Bottom-center of a box: the point where the vehicle meets the road."""
    x1, _y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, y2


def side(start: Point, end: Point, point: Point) -> float:
    """Signed side of `point` relative to the directed line start → end.

    Positive and negative are the two sides. Zero means the point is on the
    infinite line through start and end. Image y grows downward, so "left of
    the line" is not always the positive side; the sign is what the config names.
    """
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    px = point[0] - start[0]
    py = point[1] - start[1]
    return dx * py - dy * px


def crossing_sign(start: Point, end: Point, previous: Point, current: Point) -> int:
    """1 when the move arrives on the positive side, -1 on the negative side.

    0 when both points are on the same side, or the move only touches the line
    without reaching the other side. Touching is not a count: a box that wobbles
    onto the line and back must not change the total.
    """
    previous_side = side(start, end, previous)
    current_side = side(start, end, current)
    if previous_side < 0 < current_side:
        return 1
    if current_side < 0 < previous_side:
        return -1
    return 0


def segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True when segment ab meets segment cd, including an endpoint touch.

    A vehicle that passes beside the finite counting line does not count, even
    if its path would meet the infinite line through those two points.
    """
    ab_c = side(a, b, c)
    ab_d = side(a, b, d)
    cd_a = side(c, d, a)
    cd_b = side(c, d, b)
    proper = ab_c * ab_d < 0 and cd_a * cd_b < 0
    touched = (
        (ab_c == 0 and _on_segment(a, b, c))
        or (ab_d == 0 and _on_segment(a, b, d))
        or (cd_a == 0 and _on_segment(c, d, a))
        or (cd_b == 0 and _on_segment(c, d, b))
    )
    return proper or touched


def to_pixels(point: Point, width: int, height: int) -> Point:
    """Map a point stored as fractions of the frame onto pixel coordinates."""
    return point[0] * width, point[1] * height


def _on_segment(a: Point, b: Point, point: Point) -> bool:
    """`point` lies on segment ab. The caller has checked it is on the line."""
    return (
        min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
    )
