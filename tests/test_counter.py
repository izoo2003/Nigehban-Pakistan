"""Line counter on synthetic tracks, with no model and no video."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from traffic.analytics.counter import LineCounter
from traffic.analytics.draw import draw_counting

# Vertical line x = 0, y = 0..100. Left of it is the positive side (leftward).
START = (0.0, 0.0)
END = (0.0, 100.0)


@dataclass(frozen=True)
class _Box:
    xyxy: tuple[float, float, float, float]
    class_name: str


@dataclass(frozen=True)
class _Track:
    track_id: int
    detection: _Box


def _track(track_id: int, x: float, y: float = 50.0, class_name: str = "car") -> _Track:
    """A box whose bottom-center is (x, y)."""
    return _Track(track_id, _Box((x - 10.0, y - 20.0, x + 10.0, y), class_name))


def _counter() -> LineCounter:
    return LineCounter(START, END, "leftward", "rightward")


def test_one_crossing_and_a_later_frame_on_the_far_side_does_not_count_again() -> None:
    counter = _counter()
    assert counter.update([_track(1, 30.0)], 0.0) == []
    crossed = counter.update([_track(1, -30.0)], 1.0)
    assert len(crossed) == 1
    assert crossed[0].track_id == 1
    assert crossed[0].direction == "leftward"
    assert crossed[0].class_name == "car"
    assert crossed[0].timestamp_s == 1.0
    assert counter.update([_track(1, -60.0)], 2.0) == []
    assert counter.totals() == {("car", "leftward"): 1}


def test_crossing_back_counts_the_other_direction_once() -> None:
    counter = _counter()
    counter.update([_track(1, 30.0)], 0.0)
    counter.update([_track(1, -30.0)], 1.0)
    back = counter.update([_track(1, 30.0)], 2.0)
    assert [item.direction for item in back] == ["rightward"]
    wobble = counter.update([_track(1, -30.0)], 3.0)
    assert wobble == []
    assert counter.totals() == {("car", "leftward"): 1, ("car", "rightward"): 1}


def test_quick_reversal_within_cooldown_is_ignored() -> None:
    counter = LineCounter(START, END, "leftward", "rightward", recount_cooldown_seconds=1.0)
    counter.update([_track(1, -30.0)], 0.0)
    first = counter.update([_track(1, 30.0)], 1.0)
    assert [item.direction for item in first] == ["rightward"]
    rebound = counter.update([_track(1, -30.0)], 1.4)
    assert rebound == []
    assert counter.totals() == {("car", "rightward"): 1}


def test_cooldown_uses_real_elapsed_time_when_clip_is_sped_up() -> None:
    counter = LineCounter(
        START,
        END,
        "leftward",
        "rightward",
        recount_cooldown_seconds=1.0,
        time_scale=1.30,
    )
    counter.update([_track(1, -30.0)], 0.0)
    counter.update([_track(1, 30.0)], 1.0)
    # 0.80 s of video is 1.04 s of real time, so the return is past the 1.0 s cooldown.
    returned = counter.update([_track(1, -30.0)], 1.80)
    assert [item.direction for item in returned] == ["leftward"]
    assert returned[0].timestamp_s == 1.80


def test_cooldown_still_blocks_short_video_rebounds_after_time_scale() -> None:
    counter = LineCounter(
        START,
        END,
        "leftward",
        "rightward",
        recount_cooldown_seconds=1.0,
        time_scale=1.30,
    )
    counter.update([_track(1, -30.0)], 0.0)
    counter.update([_track(1, 30.0)], 1.0)
    # 0.40 s of video is 0.52 s of real time, still inside the 1.0 s cooldown.
    assert counter.update([_track(1, -30.0)], 1.40) == []


def test_negative_time_scale_is_rejected() -> None:
    with pytest.raises(ValueError, match="time_scale"):
        LineCounter(START, END, "leftward", "rightward", time_scale=0.0)


def test_return_crossing_at_or_after_cooldown_counts_once() -> None:
    counter = LineCounter(START, END, "leftward", "rightward", recount_cooldown_seconds=1.0)
    counter.update([_track(1, -30.0)], 0.0)
    counter.update([_track(1, 30.0)], 1.0)
    # Ignored jitter inside cooldown does not consume the other direction.
    assert counter.update([_track(1, -30.0)], 1.3) == []
    assert counter.update([_track(1, 30.0)], 1.6) == []
    # Genuine return at t = 2.0 (dt = 1.0 s) still counts once.
    returned = counter.update([_track(1, -30.0)], 2.0)
    assert [item.direction for item in returned] == ["leftward"]
    assert counter.totals() == {("car", "rightward"): 1, ("car", "leftward"): 1}


def test_negative_cooldown_is_rejected() -> None:
    with pytest.raises(ValueError, match="recount_cooldown_seconds"):
        LineCounter(START, END, "leftward", "rightward", recount_cooldown_seconds=-0.1)


def test_class_total_uses_the_majority_label() -> None:
    counter = _counter()
    counter.update([_track(1, 40.0, class_name="car")], 0.0)
    counter.update([_track(1, 20.0, class_name="car")], 1.0)
    crossed = counter.update([_track(1, -20.0, class_name="truck")], 2.0)
    assert crossed[0].class_name == "car"
    assert counter.totals() == {("car", "leftward"): 1}


def test_track_that_never_reaches_the_line_is_absent() -> None:
    counter = _counter()
    counter.update([_track(1, 20.0)], 0.0)
    counter.update([_track(1, 40.0)], 1.0)
    # Crosses the infinite line, but above the finite segment.
    counter.update([_track(2, -20.0, y=150.0)], 0.0)
    counter.update([_track(2, 20.0, y=150.0)], 1.0)
    assert counter.crossings == []
    assert counter.totals() == {}


def test_drop_track_forgets_position_but_keeps_the_crossing_total() -> None:
    counter = _counter()
    counter.update([_track(1, 30.0)], 0.0)
    crossed = counter.update([_track(1, -30.0)], 1.0)
    assert len(crossed) == 1
    counter.drop_track(1)
    # After a drop the same ID is a new sighting, so this frame cannot count.
    assert counter.update([_track(1, 30.0)], 2.0) == []
    assert counter.totals() == {("car", "leftward"): 1}


def test_draw_counting_leaves_the_frame_unchanged() -> None:
    image: NDArray[np.uint8] = np.zeros((120, 80, 3), dtype=np.uint8)
    original = image.copy()
    canvas = draw_counting(
        image,
        (40.0, 10.0),
        (40.0, 100.0),
        {("car", "leftward"): 2},
        "leftward",
        "rightward",
    )
    assert canvas.shape == image.shape
    assert not np.array_equal(canvas, image)
    np.testing.assert_array_equal(image, original)
