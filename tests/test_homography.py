"""Homography and road-plane projection tests, with no model and no video."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from traffic.analytics.homography import Homography, draw_calibration_overlay


def _trapezoid_homography() -> Homography:
    """Synthetic camera viewing a 10m x 6m flat road rectangle in perspective."""
    image_pts = [
        (300.0, 200.0),  # far-left  -> (0, 0)
        (600.0, 200.0),  # far-right -> (10, 0)
        (800.0, 500.0),  # near-right -> (10, 6)
        (100.0, 500.0),  # near-left -> (0, 6)
    ]
    world_pts = [
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 6.0),
        (0.0, 6.0),
    ]
    return Homography(image_pts, world_pts)


def test_corners_and_round_trip_on_perspective_trapezoid() -> None:
    homography = _trapezoid_homography()
    for img_pt, world_pt in zip(
        homography.image_points, homography.world_points_m, strict=True
    ):
        assert homography.image_to_world(img_pt) == pytest.approx(world_pt, abs=1e-4)
        assert homography.world_to_image(world_pt) == pytest.approx(img_pt, abs=1e-4)

    # Road center (5m, 3m) maps symmetrically to x = 450 px, between y=200 and y=500.
    center_img = homography.world_to_image((5.0, 3.0))
    assert center_img[0] == pytest.approx(450.0, abs=1e-3)
    assert 200.0 < center_img[1] < 500.0
    assert homography.image_to_world(center_img) == pytest.approx((5.0, 3.0), abs=1e-4)


def test_from_normalized_scales_image_points_to_frame_size() -> None:
    norm_img = [(0.3, 0.4), (0.7, 0.4), (0.9, 0.9), (0.1, 0.9)]
    world = [(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)]
    homography = Homography.from_normalized(norm_img, world, width=1000, height=500)
    assert homography.image_points[0] == (300.0, 200.0)
    assert homography.image_to_world((700.0, 200.0)) == pytest.approx((8.0, 0.0), abs=1e-4)


def test_project_box_uses_bottom_center_anchor() -> None:
    homography = _trapezoid_homography()
    # Box bottom-center is (450, 500), which is the midpoint of the near edge -> (5m, 6m).
    world = homography.project_box((400.0, 380.0, 500.0, 500.0))
    assert world == pytest.approx((5.0, 6.0), abs=1e-4)


def test_distance_and_verify_distance() -> None:
    homography = _trapezoid_homography()
    # Along the far edge: 300px = 10m -> 150px = 5m.
    assert homography.distance_m((300.0, 200.0), (450.0, 200.0)) == pytest.approx(5.0, abs=1e-4)
    # Along the near edge: 700px = 10m -> 350px = 5m (perspective foreshortening!).
    assert homography.distance_m((100.0, 500.0), (450.0, 500.0)) == pytest.approx(5.0, abs=1e-4)

    check = homography.verify_distance((100.0, 500.0), (450.0, 500.0), expected_m=5.2)
    assert check.measured_m == pytest.approx(5.0, abs=1e-4)
    assert check.abs_error_m == pytest.approx(0.2, abs=1e-4)
    assert check.rel_error_pct == pytest.approx(0.2 / 5.2 * 100.0, abs=1e-3)
    assert check.within_tolerance(10.0)
    assert not check.within_tolerance(1.0)


def test_collinear_or_bad_point_counts_are_rejected() -> None:
    world = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    with pytest.raises(ValueError, match="4 image points"):
        Homography([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], world)
    with pytest.raises(ValueError, match="collinear"):
        Homography([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)], world)
    with pytest.raises(ValueError, match="expected_m"):
        _trapezoid_homography().verify_distance((300.0, 200.0), (600.0, 200.0), 0.0)


def test_contains_image_point_inside_outside_and_on_edge() -> None:
    homography = _trapezoid_homography()
    assert homography.contains_image_point((450.0, 350.0))
    assert homography.contains_image_point((300.0, 200.0))  # far-left corner
    assert homography.contains_image_point((450.0, 200.0))  # midpoint of far edge
    assert not homography.contains_image_point((450.0, 180.0))  # above the far edge
    assert not homography.contains_image_point((50.0, 350.0))  # left of the quad


def test_draw_calibration_overlay_does_not_mutate_input() -> None:
    homography = _trapezoid_homography()
    image: NDArray[np.uint8] = np.zeros((540, 960, 3), dtype=np.uint8)
    original = image.copy()
    check = homography.verify_distance((300.0, 200.0), (600.0, 200.0), 10.0)
    canvas = draw_calibration_overlay(
        image,
        homography,
        reference_segment=((300.0, 200.0), (600.0, 200.0)),
        check=check,
    )
    assert canvas.shape == image.shape
    assert not np.array_equal(canvas, image)
    np.testing.assert_array_equal(image, original)
