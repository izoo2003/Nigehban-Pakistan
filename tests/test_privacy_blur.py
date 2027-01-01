"""Privacy blur helpers that do not load a model or a video."""

from __future__ import annotations

import numpy as np
import pytest

from traffic.privacy.blur import blur_boxes, box_area_fraction, clip_box, expand_box


def test_expand_box_grows_around_the_center() -> None:
    assert expand_box((10.0, 20.0, 30.0, 40.0), 2.0) == (0.0, 10.0, 40.0, 50.0)


def test_expand_box_rejects_scale_below_one() -> None:
    with pytest.raises(ValueError, match="scale"):
        expand_box((0.0, 0.0, 1.0, 1.0), 0.5)


def test_clip_box_stays_inside_the_frame() -> None:
    assert clip_box((-5.2, -1.0, 12.1, 8.0), 10, 6) == (0, 0, 10, 6)


def test_clip_box_returns_none_when_outside() -> None:
    assert clip_box((20.0, 20.0, 30.0, 30.0), 10, 10) is None


def test_blur_boxes_changes_the_roi_and_leaves_the_rest() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[15, 15] = 255
    blurred = blur_boxes(image, [(10.0, 10.0, 20.0, 20.0)], kernel=5, expand=1.0)
    assert not np.array_equal(blurred[10:20, 10:20], image[10:20, 10:20])
    assert np.array_equal(blurred[0:8, 0:8], image[0:8, 0:8])
    assert image[15, 15, 0] == 255


def test_box_area_fraction_flags_a_full_frame_box() -> None:
    assert box_area_fraction((0.0, 0.0, 100.0, 50.0), 100, 50) == 1.0
    assert box_area_fraction((10.0, 10.0, 20.0, 20.0), 100, 50) == 0.02


def test_blur_boxes_rejects_even_kernel() -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="kernel"):
        blur_boxes(image, [(1.0, 1.0, 4.0, 4.0)], kernel=4, expand=1.0)
