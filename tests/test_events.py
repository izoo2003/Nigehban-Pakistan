"""Event models, incident deduplication, and JSONL writer tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from traffic.events.models import EventType, TrafficEvent
from traffic.events.recorder import EventRecorder
from traffic.events.writer import (
    JsonlEventWriter,
    read_jsonl_events,
    save_evidence_frame,
)


def test_traffic_event_dict_round_trip() -> None:
    event = TrafficEvent(
        event_id="wrong_way:12:far_lane",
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
    assert payload["track_id"] == 12
    assert payload["timestamp_s"] == 14.267
    restored = TrafficEvent.from_dict(payload)
    assert restored == event


def test_event_recorder_emits_one_event_per_incident_no_duplicates() -> None:
    recorder = EventRecorder()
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
    recorder = EventRecorder()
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
