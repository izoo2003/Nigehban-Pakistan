"""Top-down projection plot tests, with no model and no video."""

from __future__ import annotations

import numpy as np
import pytest

from traffic.analytics.topdown import TopDownLane, render_topdown_plot


def test_render_topdown_plot_with_empty_tracks() -> None:
    canvas = render_topdown_plot(
        {},
        calibration_quad_m=[(0.0, 0.0), (6.0, 0.0), (6.0, 7.0), (0.0, 7.0)],
        canvas_size=(640, 360),
    )
    assert canvas.shape == (360, 640, 3)
    assert canvas.dtype == np.uint8
    assert canvas.std() > 0


def test_render_topdown_plot_draws_lanes_and_trajectories() -> None:
    lanes = [
        TopDownLane(
            name="far_lane",
            polygon_m=((0.0, 0.0), (6.0, 0.0), (6.0, 3.5), (0.0, 3.5)),
            allowed_direction=(-1.0, 0.0),
        ),
        TopDownLane(
            name="near_lane",
            polygon_m=((0.0, 3.5), (6.0, 3.5), (6.0, 7.0), (0.0, 7.0)),
            allowed_direction=(1.0, 0.0),
        ),
    ]
    trajectories = {
        1: [(0.5, 5.0), (2.5, 5.1), (5.0, 5.0)],
        2: [(5.5, 1.5), (3.0, 1.6), (0.5, 1.5)],
        # Outlier point far outside bounds is clipped without crashing.
        3: [(2.0, 2.0), (500.0, -500.0), (2.5, 2.0)],
    }
    empty = render_topdown_plot({}, lanes=lanes, canvas_size=(640, 360))
    populated = render_topdown_plot(
        trajectories,
        calibration_quad_m=[(0.0, 0.0), (6.0, 0.0), (6.0, 7.0), (0.0, 7.0)],
        lanes=lanes,
        counting_line_m=((3.0, 0.0), (3.0, 7.0)),
        wrong_way_ids={2},
        track_labels={1: "#1 32 km/h", 2: "#2 WRONG WAY"},
        canvas_size=(640, 360),
    )
    assert populated.shape == (360, 640, 3)
    assert not np.array_equal(populated, empty)


def test_render_topdown_plot_rejects_tiny_canvas() -> None:
    with pytest.raises(ValueError, match="canvas_size"):
        render_topdown_plot({}, canvas_size=(50, 50))
