"""Event storage. Shared tests run on SQLite and, when present, TimescaleDB."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from traffic.events.models import EventType, TrafficEvent
from traffic.events.store import SqliteEventStore
from traffic.events.store_protocol import EventStore
from traffic.events.timescale_store import TimescaleEventStore

MakeEvent = Callable[[int], TrafficEvent]
StoredEvents = Callable[[Path], list[TrafficEvent]]
OpenStore = Callable[..., EventStore]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "nested" / "events.db"  # the store must create the folder


@pytest.fixture(params=["sqlite", "timescale"])
def open_store(
    request: pytest.FixtureRequest, db_path: Path
) -> Iterator[OpenStore]:
    """Open the store under test. Timescale tests skip when the server is absent."""
    opened: list[EventStore] = []

    def build(*, readonly: bool = False) -> EventStore:
        store: EventStore
        if request.param == "sqlite":
            store = SqliteEventStore(db_path, readonly=readonly)
        else:
            url = request.getfixturevalue("timescale_url")
            store = TimescaleEventStore(url, readonly=readonly)
        opened.append(store)
        return store

    if request.param == "timescale":
        url = request.getfixturevalue("timescale_url")
        with TimescaleEventStore(url) as store:
            store.add([])  # create the hypertable
        import psycopg

        with psycopg.connect(url) as connection:
            connection.execute("TRUNCATE events")
            connection.commit()
    yield build
    for store in opened:
        store.close()


def _rows(store: EventStore) -> list[TrafficEvent]:
    return store.list_events(newest_first=False)


def test_events_round_trip(open_store: OpenStore, make_event: MakeEvent) -> None:
    with_evidence = replace(
        make_event(2),
        event_type=EventType.OVERSPEED,
        evidence_frame="outputs/evidence/run1/a.jpg",
        details={"speed_kmh": 71.3, "note": "تیز"},
    )
    store = open_store()
    assert store.add([make_event(1), with_evidence]) == 2
    assert _rows(store) == [make_event(1), with_evidence]


def test_same_event_twice_gives_one_row(
    open_store: OpenStore, make_event: MakeEvent
) -> None:
    store = open_store()
    assert store.add([make_event(1), make_event(1)]) == 1
    assert store.add([make_event(1), make_event(2)]) == 1
    assert store.add([make_event(1), make_event(2)]) == 0
    assert _rows(store) == [make_event(1), make_event(2)]


def test_first_copy_is_kept(open_store: OpenStore, make_event: MakeEvent) -> None:
    store = open_store()
    store.add([make_event(1)])
    store.add([replace(make_event(1), class_name="bus")])
    assert _rows(store) == [make_event(1)]


def test_failed_batch_writes_nothing(
    open_store: OpenStore, make_event: MakeEvent
) -> None:
    broken = replace(make_event(2), class_name=None)  # type: ignore[arg-type]
    store = open_store()
    with pytest.raises(Exception, match="class_name"):
        store.add([make_event(1), broken])
    assert _rows(store) == []
    assert store.add([make_event(1)]) == 1  # still usable afterwards


def test_added_events_are_visible_to_other_connections_at_once(
    open_store: OpenStore, make_event: MakeEvent, db_path: Path, stored_events: StoredEvents
) -> None:
    store = open_store()
    store.add([make_event(1)])
    if isinstance(store, SqliteEventStore):
        assert stored_events(db_path) == [make_event(1)]
    else:
        reader = open_store(readonly=True)
        assert _rows(reader) == [make_event(1)]


def test_data_survives_reopening(
    open_store: OpenStore, make_event: MakeEvent
) -> None:
    first = open_store()
    first.add([make_event(1)])
    first.close()
    second = open_store()
    assert second.add([make_event(1), make_event(2)]) == 1
    assert _rows(second) == [make_event(1), make_event(2)]


def test_empty_batch_is_accepted(open_store: OpenStore) -> None:
    assert open_store().add([]) == 0


def test_queries_return_stored_events(
    open_store: OpenStore, make_event: MakeEvent
) -> None:
    first = make_event(1)
    second = replace(make_event(2), camera_id="cam2", run_id="run2")
    store = open_store()
    store.add([first, second])
    assert store.list_camera_ids() == ["cam1", "cam2"]
    assert store.get_event(first.event_id) == first
    assert store.get_event("missing") is None
    assert store.list_events() == [second, first]
    assert store.list_events(camera_id="cam1") == [first]
    assert store.list_events(run_id="run2") == [second]
    assert store.list_events(limit=1, offset=1) == [first]


def test_readonly_store_can_read_but_not_write(
    open_store: OpenStore, make_event: MakeEvent
) -> None:
    writer = open_store()
    writer.add([make_event(1)])
    reader = open_store(readonly=True)
    assert reader.list_events() == [make_event(1)]
    with pytest.raises(Exception, match="read-only"):
        reader.add([make_event(2)])


def test_readonly_store_can_be_queried_from_another_thread(
    open_store: OpenStore, make_event: MakeEvent
) -> None:
    writer = open_store()
    writer.add([make_event(1)])
    reader = open_store(readonly=True)
    cameras: list[str] = []
    errors: list[Exception] = []

    def read() -> None:
        try:
            cameras.extend(reader.list_camera_ids())
            reader.close()
        except Exception as exc:  # noqa: BLE001  # sqlite and Timescale raise different types
            errors.append(exc)

    worker = threading.Thread(target=read)
    worker.start()
    worker.join()
    assert errors == []
    assert cameras == ["cam1"]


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


def test_readonly_store_does_not_create_a_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "absent.db"
    with pytest.raises(FileNotFoundError, match="not found"):
        SqliteEventStore(missing, readonly=True)
    assert not missing.exists()
