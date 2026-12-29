"""Event models, incident deduplication, and JSONL writer tests."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from traffic.events.models import EventType, TrafficEvent
from traffic.events.recorder import EventRecorder, new_run_id
from traffic.events.writer import (
    JsonlEventWriter,
    read_jsonl_events,
    save_evidence_frame,
)


def test_traffic_event_dict_round_trip() -> None:
    event = TrafficEvent(
        event_id="cam1:run1:wrong_way:12:far_lane",
        camera_id="cam1",
        run_id="run1",
        emitted_at=datetime(2026, 12, 29, 10, 42, 0, 123456, tzinfo=UTC),
        event_type=EventType.WRONG_WAY,
        track_id=12,
        class_name="motorcycle",
        timestamp_s=14.267,
        frame_index=428,
        evidence_frame="outputs/phase2/evidence/wrong_way_id12_t0014.27s_far_lane.jpg",
        details={"lane": "far_lane", "streak_frames": 5},
    )
    payload = event.to_dict()
    assert payload["type"] == "wrong_way"
    assert payload["emitted_at"] == "2026-12-29T10:42:00.123456+00:00"
    assert payload["track_id"] == 12
    assert payload["timestamp_s"] == 14.267
    restored = TrafficEvent.from_dict(payload)
    assert restored == event


def test_event_recorder_emits_one_event_per_incident_no_duplicates() -> None:
    recorder = EventRecorder("cam1", "run1")
    first = recorder.record(
        event_type=EventType.WRONG_WAY,
        track_id=7,
        class_name="car",
        timestamp_s=5.0,
        frame_index=150,
        incident_key="far_lane",
        details={"lane": "far_lane"},
    )
    dup = recorder.record(
        event_type=EventType.WRONG_WAY,
        track_id=7,
        class_name="car",
        timestamp_s=5.2,
        frame_index=156,
        incident_key="far_lane",
        details={"lane": "far_lane"},
    )
    other_lane = recorder.record(
        event_type=EventType.WRONG_WAY,
        track_id=7,
        class_name="car",
        timestamp_s=8.0,
        frame_index=240,
        incident_key="near_lane",
        details={"lane": "near_lane"},
    )
    crossing = recorder.record(
        event_type=EventType.LINE_CROSSING,
        track_id=7,
        class_name="car",
        timestamp_s=6.0,
        frame_index=180,
        incident_key="leftward",
        details={"direction": "leftward"},
    )

    assert first is not None
    assert dup is None
    assert other_lane is not None
    assert crossing is not None
    assert len(recorder.events) == 3
    assert recorder.has_incident(EventType.WRONG_WAY, 7, "far_lane")


def _crossing(recorder: EventRecorder) -> TrafficEvent | None:
    return recorder.record(
        event_type=EventType.LINE_CROSSING,
        track_id=4,
        class_name="qingqi",
        timestamp_s=2.067,
        frame_index=62,
        incident_key="rightward",
    )


def test_same_incident_in_another_run_or_camera_gets_its_own_id() -> None:
    before = datetime.now(UTC)
    first = _crossing(EventRecorder("cam1", "run1"))
    second = _crossing(EventRecorder("cam1", "run2"))
    other_camera = _crossing(EventRecorder("cam2", "run1"))
    assert first is not None and second is not None and other_camera is not None
    assert first.event_id == "cam1:run1:line_crossing:4:rightward"
    assert len({first.event_id, second.event_id, other_camera.event_id}) == 3
    assert (first.camera_id, first.run_id) == ("cam1", "run1")
    assert before <= first.emitted_at <= datetime.now(UTC)


def test_run_ids_are_unique_and_contain_no_separator() -> None:
    run_id = new_run_id()
    assert re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{4}", run_id)


def test_jsonl_writer_and_evidence_frame_persistence(tmp_path: Path) -> None:
    image: NDArray[np.uint8] = np.full((120, 160, 3), 40, dtype=np.uint8)
    evidence_dir = tmp_path / "evidence"
    evidence_path = save_evidence_frame(
        image,
        evidence_dir,
        EventType.WRONG_WAY,
        track_id=42,
        timestamp_s=12.4,
        incident_key="near_lane",
    )
    assert evidence_path.is_file()
    assert evidence_path.suffix == ".jpg"

    jsonl_path = tmp_path / "events.jsonl"
    recorder = EventRecorder("cam1", "run1")
    ev1 = recorder.record(
        event_type=EventType.WRONG_WAY,
        track_id=42,
        class_name="motorcycle",
        timestamp_s=12.4,
        frame_index=372,
        incident_key="near_lane",
        evidence_frame=str(evidence_path),
        details={"lane": "near_lane", "opposing_distance_m": 2.3},
    )
    ev2 = recorder.record(
        event_type=EventType.OVERSPEED,
        track_id=18,
        class_name="car",
        timestamp_s=20.0,
        frame_index=600,
        incident_key="overspeed",
        details={"speed_kmh": 68.5},
    )
    assert ev1 is not None and ev2 is not None

    with JsonlEventWriter(jsonl_path) as writer:
        writer.write(ev1)
        writer.write(ev2)
        assert writer.count == 2

    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    loaded = read_jsonl_events(jsonl_path)
    assert loaded == [ev1, ev2]
