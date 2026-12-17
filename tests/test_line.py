"""Counting-line geometry, with no model and no video."""

from __future__ import annotations

from traffic.analytics.line import (
    anchor,
    crossing_sign,
    segments_cross,
    side,
    to_pixels,
)

# A vertical line x = 0, from y = 0 to y = 10. The left side is positive.
LINE = ((0.0, 0.0), (0.0, 10.0))


def test_anchor_is_the_bottom_center() -> None:
    assert anchor((0.0, 10.0, 20.0, 40.0)) == (10.0, 40.0)


def test_path_that_crosses_the_segment_counts() -> None:
    assert segments_cross((-1.0, 5.0), (1.0, 5.0), *LINE)


def test_path_that_misses_the_segment_does_not_count() -> None:
    # Meets the infinite line above the segment, not the segment itself.
    assert not segments_cross((-1.0, 20.0), (1.0, 20.0), *LINE)


def test_endpoint_touch_counts() -> None:
    assert segments_cross((-2.0, 0.0), (0.0, 0.0), *LINE)


def test_parallel_motion_does_not_count() -> None:
    assert not segments_cross((0.0, 0.0), (10.0, 0.0), (0.0, 5.0), (10.0, 5.0))


def test_the_two_directions_have_opposite_signs() -> None:
    start, end = LINE
    left = side(start, end, (-1.0, 5.0))
    right = side(start, end, (1.0, 5.0))
    assert left > 0
    assert right < 0
    left_to_right = crossing_sign(start, end, (-5.0, 5.0), (5.0, 5.0))
    right_to_left = crossing_sign(start, end, (5.0, 5.0), (-5.0, 5.0))
    assert left_to_right == -right_to_left
    assert left_to_right != 0
    assert crossing_sign(start, end, (-5.0, 5.0), (-1.0, 5.0)) == 0


def test_to_pixels_scales_each_axis() -> None:
    assert to_pixels((0.5, 0.25), 960, 540) == (480.0, 135.0)
