"""Wrong-way lane geometry and state-machine tests, with no model and no video."""

from __future__ import annotations

import pytest

from traffic.analytics.wrong_way import (
    LaneZone,
    WrongWayDetector,
    WrongWayObservation,
    point_in_polygon,
)

# Simple rectangular lanes in one synthetic coordinate space (meters).
FAR_LANE = LaneZone(
    name="far_lane",
    polygon=((0.0, 0.0), (20.0, 0.0), (20.0, 3.5), (0.0, 3.5)),
    allowed_direction=(1.0, 0.0),  # rightward allowed
)
NEAR_LANE = LaneZone(
    name="near_lane",
    polygon=((0.0, 3.5), (20.0, 3.5), (20.0, 7.0), (0.0, 7.0)),
    allowed_direction=(-1.0, 0.0),  # leftward allowed
)


def _obs(
    track_id: int, x: float, y: float, class_name: str = "motorcycle"
) -> WrongWayObservation:
    return WrongWayObservation(
        track_id=track_id,
        class_name=class_name,
        lane_point=(x, y),
        motion_point=(x, y),
    )


def test_point_in_polygon_handles_inside_outside_boundary_and_concave() -> None:
    square = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
    assert point_in_polygon((5.0, 5.0), square)
    assert point_in_polygon((0.0, 5.0), square)  # on boundary
    assert not point_in_polygon((-1.0, 5.0), square)
    assert not point_in_polygon((11.0, 5.0), square)

    # Concave L-shaped polygon
    l_shape = ((0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0))
    assert point_in_polygon((2.0, 8.0), l_shape)
    assert not point_in_polygon((8.0, 8.0), l_shape)


def test_normal_direction_track_is_never_flagged() -> None:
    detector = WrongWayDetector(
        [FAR_LANE, NEAR_LANE],
        min_consecutive_frames=4,
        min_step_m=0.2,
        min_total_distance_m=1.0,
    )
    for i in range(12):
        # Far lane moving rightward (+X): legal
        # Near lane moving leftward (-X): legal
        alerts = detector.update(
            [_obs(1, 1.0 + i * 0.5, 1.5), _obs(2, 18.0 - i * 0.5, 5.0)],
            timestamp_s=i * 0.1,
        )
        assert alerts == []
    assert detector.alerts == []


def test_stationary_and_jittering_vehicle_is_never_flagged() -> None:
    detector = WrongWayDetector(
        [FAR_LANE],
        min_consecutive_frames=3,
        min_step_m=0.2,
        min_total_distance_m=0.5,
    )
    # Parked van with box jitter oscillating around (10.0, 1.5), never moving >= 0.2m from anchor.
    jitter_xs = [10.0, 9.92, 10.05, 9.88, 10.01, 9.91, 9.95, 10.03, 9.89, 10.0]
    for i, x in enumerate(jitter_xs):
        assert detector.update([_obs(99, x, 1.5, "truck")], i * 0.1) == []
    assert detector.alerts == []


def test_wrong_way_flags_only_after_n_consistent_frames_and_once_per_incident() -> None:
    detector = WrongWayDetector(
        [FAR_LANE],
        min_consecutive_frames=4,
        min_step_m=0.2,
        min_total_distance_m=1.5,
        opposing_cos_threshold=-0.5,
    )
    # Initial observation sets anchor (streak=0)
    assert detector.update([_obs(5, 15.0, 1.5, "car")], 0.0) == []
    # Steps 1..3: opposing (-0.5m each -> 1.5m), streak < 4 -> not flagged yet
    for step in range(1, 4):
        assert detector.update([_obs(5, 15.0 - step * 0.5, 1.5, "car")], step * 0.1) == []
    # Step 4: streak=4, total opposing distance = 2.0m >= 1.5m -> flagged!
    alerts = detector.update([_obs(5, 13.0, 1.5, "truck")], 0.4)
    assert len(alerts) == 1
    assert alerts[0].track_id == 5
    assert alerts[0].lane_name == "far_lane"
    assert alerts[0].class_name == "car"  # majority vote
    assert alerts[0].streak_frames == 4
    assert alerts[0].opposing_distance_m == pytest.approx(2.0)

    # Continuing wrong-way in the same lane does NOT emit duplicate alerts.
    for step in range(5, 9):
        assert detector.update([_obs(5, 15.0 - step * 0.5, 1.5, "car")], step * 0.1) == []
    assert len(detector.alerts) == 1
    assert detector.flagged_track_ids == {5}


def test_brief_wrong_way_jitter_resets_when_vehicle_resumes_normal_heading() -> None:
    detector = WrongWayDetector(
        [FAR_LANE],
        min_consecutive_frames=4,
        min_step_m=0.2,
        min_total_distance_m=1.0,
    )
    # 3 wrong-way frames, then 1 forward frame, then 3 wrong-way frames -> never reaches 4!
    xs = [10.0, 9.5, 9.0, 8.5, 9.2, 8.7, 8.2, 7.7]
    for idx, x in enumerate(xs):
        assert detector.update([_obs(3, x, 1.5)], idx * 0.1) == []
    assert detector.alerts == []


def test_track_outside_all_lanes_is_ignored() -> None:
    detector = WrongWayDetector([FAR_LANE], min_consecutive_frames=2, min_step_m=0.1, min_total_distance_m=0.2)
    for i in range(6):
        assert detector.update([_obs(1, 10.0 - i * 0.5, 9.0)], i * 0.1) == []
    assert detector.alerts == []


def test_drop_track_resets_the_streak_but_keeps_the_alert() -> None:
    detector = WrongWayDetector(
        [FAR_LANE],
        min_consecutive_frames=4,
        min_step_m=0.2,
        min_total_distance_m=1.5,
        opposing_cos_threshold=-0.5,
    )
    detector.update([_obs(5, 15.0, 1.5, "car")], 0.0)
    for step in range(1, 5):
        detector.update([_obs(5, 15.0 - step * 0.5, 1.5, "car")], step * 0.1)
    assert detector.flagged_track_ids == {5}
    detector.drop_track(5)
    # A dropped ID starts over, so one opposing step is not enough to flag again.
    assert detector.update([_obs(5, 12.5, 1.5, "car")], 0.5) == []
    assert detector.update([_obs(5, 12.0, 1.5, "car")], 0.6) == []
    assert detector.flagged_track_ids == {5}


def test_invalid_detector_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        WrongWayDetector([])
    with pytest.raises(ValueError):
        WrongWayDetector([FAR_LANE], min_consecutive_frames=0)
    with pytest.raises(ValueError):
        WrongWayDetector([FAR_LANE], opposing_cos_threshold=0.1)


def test_draw_lanes_and_phase2_tracks_do_not_mutate_input() -> None:
    import numpy as np
    from numpy.typing import NDArray

    from traffic.analytics.draw import draw_lanes, draw_phase2_tracks
    from traffic.analytics.speed import SpeedReading
    from traffic.detection.detector import Detection
    from traffic.tracking.tracker import Track

    image: NDArray[np.uint8] = np.zeros((160, 240, 3), dtype=np.uint8)
    original = image.copy()
    lane = LaneZone("near_lane", ((10.0, 80.0), (220.0, 80.0), (220.0, 150.0), (10.0, 150.0)), (-1.0, 0.0))
    with_lanes = draw_lanes(image, [lane], [((160.0, 115.0), (80.0, 115.0))])
    assert not np.array_equal(with_lanes, image)
    np.testing.assert_array_equal(image, original)

    track = Track(4, Detection((40.0, 60.0, 90.0, 110.0), 0.9, 3, "motorcycle"))
    reading = SpeedReading(4, 28.4, 29.0, 2.0, 0.25, (2.0, 5.0))
    with_tracks = draw_phase2_tracks(image, [track], {4: reading}, wrong_way_ids={4})
    assert not np.array_equal(with_tracks, image)
    np.testing.assert_array_equal(image, original)
