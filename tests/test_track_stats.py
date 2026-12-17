"""Track lifetime statistics and track drawing, without a model or video."""

from __future__ import annotations

import numpy as np
import pytest

from traffic.detection.detector import Detection
from traffic.tracking.draw import draw_tracks, track_color
from traffic.tracking.stats import TrackStats
from traffic.tracking.tracker import Track


def _track(track_id: int, class_name: str = "car") -> Track:
    return Track(track_id, Detection((10, 10, 50, 40), 0.9, 2, class_name))


def test_empty_summary() -> None:
    summary = TrackStats().summary(short_track_seconds=1.0)
    assert summary.unique_ids == 0
    assert summary.short_tracks == 0
    assert summary.longest == ()


def test_lifetimes_and_short_tracks() -> None:
    stats = TrackStats()
    for step in range(31):  # track 1 lives 0.0 s .. 3.0 s
        t = step / 10
        tracks = [_track(1)]
        if step < 5:  # track 2 lives 0.0 s .. 0.4 s
            tracks.append(_track(2))
        stats.update(tracks, t)

    summary = stats.summary(short_track_seconds=1.0)
    assert summary.unique_ids == 2
    assert summary.short_tracks == 1
    assert summary.median_duration_s == pytest.approx((3.0 + 0.4) / 2)
    assert summary.longest[0].track_id == 1
    assert summary.longest[0].duration_s == pytest.approx(3.0)
    assert summary.longest[0].frames == 31


def test_longest_is_capped_and_sorted() -> None:
    stats = TrackStats()
    for track_id in range(1, 8):
        stats.update([_track(track_id)], 0.0)
        stats.update([_track(track_id)], float(track_id))
    longest = stats.summary(1.0, top=3).longest
    assert [life.track_id for life in longest] == [7, 6, 5]


def test_main_class_is_majority_vote() -> None:
    stats = TrackStats()
    for i, name in enumerate(["car", "truck", "car", "car"]):
        stats.update([_track(1, name)], float(i))
    assert stats.summary(1.0).longest[0].main_class == "car"


def test_track_color_is_stable_and_varies() -> None:
    assert track_color(3) == track_color(3)
    assert len({track_color(i) for i in range(1, 11)}) == 10


def test_draw_tracks_returns_changed_copy() -> None:
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    drawn = draw_tracks(image, [_track(4)])
    assert drawn.shape == image.shape
    assert drawn.any()
    assert not image.any()
