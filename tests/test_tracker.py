"""ByteTrack wrapper on synthetic boxes, without a model or video."""

from __future__ import annotations

import pytest

from traffic.config import TrackingConfig
from traffic.detection.detector import Detection
from traffic.tracking.tracker import VehicleTracker, to_sv_detections

FPS = 15.0
CONFIG = TrackingConfig(
    activation_confidence=0.5,
    high_confidence=0.4,
    match_iou=0.1,
    min_consecutive_frames=2,
    lost_track_seconds=1.0,
    short_track_seconds=1.0,
)


def _car(x: float, y: float = 100.0, class_name: str = "car", class_id: int = 2) -> Detection:
    return Detection(
        xyxy=(x, y, x + 60.0, y + 40.0),
        confidence=0.9,
        class_id=class_id,
        class_name=class_name,
    )


def _run(tracker: VehicleTracker, frames: list[list[Detection]], start: int = 0) -> list[set[int]]:
    return [
        {t.track_id for t in tracker.update(dets, (start + i) / FPS)}
        for i, dets in enumerate(frames)
    ]


def test_to_sv_detections_round_trips_fields() -> None:
    packed = to_sv_detections([_car(10), _car(200, class_name="bus", class_id=5)])
    assert packed.xyxy.shape == (2, 4)
    assert list(packed.class_id) == [2, 5]
    assert list(packed.data["class_name"]) == ["car", "bus"]


def test_to_sv_detections_empty() -> None:
    packed = to_sv_detections([])
    assert packed.xyxy.shape == (0, 4)
    assert len(packed) == 0


def test_moving_box_keeps_one_id() -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    ids = _run(tracker, [[_car(10 + 8 * i)] for i in range(40)])
    confirmed = [frame for frame in ids if frame]
    assert len(confirmed) >= 38
    assert set.union(*confirmed) == confirmed[0]
    assert len(confirmed[0]) == 1


def test_two_separate_boxes_get_two_ids() -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    ids = _run(tracker, [[_car(10 + 5 * i, y=50), _car(10 + 5 * i, y=400)] for i in range(10)])
    assert len(ids[-1]) == 2


def test_id_survives_short_gap() -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    before = _run(tracker, [[_car(10 + 8 * i)] for i in range(10)])
    _run(tracker, [[] for _ in range(5)], start=10)  # 0.33 s, under lost_track_seconds
    after = _run(tracker, [[_car(10 + 8 * i)] for i in range(15, 20)], start=15)
    assert after[-1] == before[-1]


def test_new_id_after_long_gap() -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    before = _run(tracker, [[_car(10 + 8 * i)] for i in range(10)])
    _run(tracker, [[] for _ in range(30)], start=10)  # 2 s, over lost_track_seconds
    after = _run(tracker, [[_car(10)] for _ in range(5)], start=40)
    assert after[-1]
    assert after[-1].isdisjoint(before[-1])


def test_class_name_is_preserved() -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    tracks = []
    for i in range(5):
        tracks = tracker.update(
            [_car(10 + 5 * i, y=50), _car(300, y=300, class_name="bus", class_id=5)], i / FPS
        )
    assert sorted(t.detection.class_name for t in tracks) == ["bus", "car"]
    for track in tracks:
        expected_id = 5 if track.detection.class_name == "bus" else 2
        assert track.detection.class_id == expected_id


def test_empty_input_returns_empty_list() -> None:
    assert VehicleTracker(CONFIG, FPS).update([], 0.0) == []


@pytest.mark.parametrize("confidence", [0.3, 0.45])
def test_box_below_activation_does_not_start_track(confidence: float) -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    weak = Detection(xyxy=(10, 10, 70, 50), confidence=confidence, class_id=2, class_name="car")
    for i in range(5):
        assert tracker.update([weak], i / FPS) == []


def test_low_confidence_box_extends_existing_track() -> None:
    tracker = VehicleTracker(CONFIG, FPS)
    started = _run(tracker, [[_car(10 + 8 * i)] for i in range(5)])
    weak = [
        Detection(xyxy=_car(10 + 8 * i).xyxy, confidence=0.3, class_id=2, class_name="car")
        for i in range(5, 10)
    ]
    extended = _run(tracker, [[d] for d in weak], start=5)
    assert extended[-1] == started[-1]


def test_invalid_fps_is_rejected() -> None:
    with pytest.raises(ValueError):
        VehicleTracker(CONFIG, 0)
