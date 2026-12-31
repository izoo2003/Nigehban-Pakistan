"""SQLite event storage. No bus, model or video needed."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from traffic.events.models import EventType, TrafficEvent
from traffic.events.store import SqliteEventStore

MakeEvent = Callable[[int], TrafficEvent]
StoredEvents = Callable[[Path], list[TrafficEvent]]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "nested" / "events.db"  # the store must create the folder


def test_events_round_trip(
    db_path: Path, make_event: MakeEvent, stored_events: StoredEvents
) -> None:
    with_evidence = replace(
        make_event(2),
        event_type=EventType.OVERSPEED,
        evidence_frame="outputs/evidence/run1/a.jpg",
        details={"speed_kmh": 71.3, "note": "تیز"},
    )
    with SqliteEventStore(db_path) as store:
        assert store.add([make_event(1), with_evidence]) == 2
    assert stored_events(db_path) == [make_event(1), with_evidence]


def test_same_event_twice_gives_one_row(
    db_path: Path, make_event: MakeEvent, stored_events: StoredEvents
) -> None:
    with SqliteEventStore(db_path) as store:
        assert store.add([make_event(1), make_event(1)]) == 1
        assert store.add([make_event(1), make_event(2)]) == 1
        assert store.add([make_event(1), make_event(2)]) == 0
    assert stored_events(db_path) == [make_event(1), make_event(2)]


def test_first_copy_is_kept(
    db_path: Path, make_event: MakeEvent, stored_events: StoredEvents
) -> None:
    with SqliteEventStore(db_path) as store:
        store.add([make_event(1)])
        store.add([replace(make_event(1), class_name="bus")])
    assert stored_events(db_path) == [make_event(1)]


def test_failed_batch_writes_nothing(
    db_path: Path, make_event: MakeEvent, stored_events: StoredEvents
) -> None:
    broken = replace(make_event(2), class_name=None)  # type: ignore[arg-type]
    with SqliteEventStore(db_path) as store:
        with pytest.raises(sqlite3.IntegrityError, match="class_name"):
            store.add([make_event(1), broken])
        assert stored_events(db_path) == []
        assert store.add([make_event(1)]) == 1  # still usable afterwards


def test_added_events_are_visible_to_other_connections_at_once(
    db_path: Path, make_event: MakeEvent, stored_events: StoredEvents
) -> None:
    with SqliteEventStore(db_path) as store:
        store.add([make_event(1)])
        assert stored_events(db_path) == [make_event(1)]


def test_data_survives_reopening(
    db_path: Path, make_event: MakeEvent, stored_events: StoredEvents
) -> None:
    with SqliteEventStore(db_path) as store:
        store.add([make_event(1)])
    with SqliteEventStore(db_path) as store:
        assert store.add([make_event(1), make_event(2)]) == 1
    assert stored_events(db_path) == [make_event(1), make_event(2)]


def test_empty_batch_is_accepted(db_path: Path) -> None:
    with SqliteEventStore(db_path) as store:
        assert store.add([]) == 0


def test_emitted_at_is_stored_as_sortable_utc_text(
    db_path: Path, make_event: MakeEvent
) -> None:
    karachi = timezone(timedelta(hours=5))
    event = replace(make_event(1), emitted_at=datetime(2026, 12, 29, 15, 0, tzinfo=karachi))
    with SqliteEventStore(db_path) as store:
        store.add([event])
    with closing(sqlite3.connect(db_path)) as connection:
        (text,) = connection.execute("SELECT emitted_at FROM events").fetchone()
    assert text == "2026-12-29T10:00:00.000000+00:00"


def test_queries_return_stored_events(
    db_path: Path, make_event: MakeEvent
) -> None:
    first = make_event(1)
    second = replace(make_event(2), camera_id="cam2", run_id="run2")
    with SqliteEventStore(db_path) as store:
        store.add([first, second])
        assert store.list_camera_ids() == ["cam1", "cam2"]
        assert store.get_event(first.event_id) == first
        assert store.get_event("missing") is None
        assert store.list_events() == [second, first]
        assert store.list_events(camera_id="cam1") == [first]
        assert store.list_events(run_id="run2") == [second]
        assert store.list_events(limit=1, offset=1) == [first]


def test_readonly_store_can_read_but_not_write(
    db_path: Path, make_event: MakeEvent
) -> None:
    with SqliteEventStore(db_path) as store:
        store.add([make_event(1)])
    with SqliteEventStore(db_path, readonly=True) as store:
        assert store.list_events() == [make_event(1)]
        with pytest.raises(sqlite3.OperationalError, match="read-only"):
            store.add([make_event(2)])


def test_readonly_store_can_be_queried_from_another_thread(
    db_path: Path, make_event: MakeEvent
) -> None:
    with SqliteEventStore(db_path) as store:
        store.add([make_event(1)])
    reader = SqliteEventStore(db_path, readonly=True)
    cameras: list[str] = []
    errors: list[Exception] = []

    def read() -> None:
        try:
            cameras.extend(reader.list_camera_ids())
            reader.close()
        except sqlite3.Error as exc:
            errors.append(exc)

    worker = threading.Thread(target=read)
    worker.start()
    worker.join()
    assert errors == []
    assert cameras == ["cam1"]


def test_readonly_store_does_not_create_a_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "absent.db"
    with pytest.raises(FileNotFoundError, match="not found"):
        SqliteEventStore(missing, readonly=True)
    assert not missing.exists()
