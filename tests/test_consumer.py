"""Consumer crash and recovery rules, on the in-memory bus. No server needed."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from traffic.events.bus import BusMessage, EventBusError, GroupStart, UnknownGroupError
from traffic.events.consumer import EventConsumer
from traffic.events.memory_bus import InMemoryEventBus
from traffic.events.models import TrafficEvent
from traffic.events.store import SqliteEventStore

GROUP = "storage"
CONSUMER = "storage-1"
RETRY_SECONDS = 5.0
MakeEvent = Callable[[int], TrafficEvent]
StoredEvents = Callable[[Path], list[TrafficEvent]]


class Crash(BaseException):
    """Stands in for the process dying: nothing in the code under test catches it."""


class FaultyBus(InMemoryEventBus):
    """Raises a chosen error once, at a chosen point."""

    def __init__(self) -> None:
        super().__init__(max_length=1000)
        self.fail_before_ack: BaseException | None = None
        self.lose_read_reply: BaseException | None = None
        self.fail_create_group: BaseException | None = None

    def create_group(self, group: str, *, start: GroupStart = "oldest") -> None:
        if error := self.fail_create_group:
            self.fail_create_group = None
            raise error
        super().create_group(group, start=start)

    def read(
        self, group: str, consumer: str, *, count: int, block_ms: int
    ) -> list[BusMessage]:
        messages = super().read(group, consumer, count=count, block_ms=block_ms)
        if error := self.lose_read_reply:
            self.lose_read_reply = None
            raise error  # the events are already pending for this consumer
        return messages

    def ack(self, group: str, message_ids: Sequence[str]) -> int:
        if error := self.fail_before_ack:
            self.fail_before_ack = None
            raise error
        return super().ack(group, message_ids)

    def forget_group(self, group: str) -> None:
        del self._groups[group]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "events.db"


@pytest.fixture
def store(db_path: Path) -> Iterator[SqliteEventStore]:
    with SqliteEventStore(db_path) as store:
        yield store


@pytest.fixture
def bus() -> FaultyBus:
    return FaultyBus()


def _consumer(
    bus: InMemoryEventBus, store: SqliteEventStore, sleeps: list[float] | None = None
) -> EventConsumer:
    return EventConsumer(
        bus,
        store,
        group=GROUP,
        consumer=CONSUMER,
        batch_size=2,
        block_ms=1,
        retry_seconds=RETRY_SECONDS,
        sleep=(sleeps if sleeps is not None else []).append,
    )


def _run_until_stored(consumer: EventConsumer, total: int, max_checks: int = 200) -> None:
    checks = iter(range(max_checks))

    def should_stop() -> bool:
        assert next(checks, None) is not None, "the consumer never finished"
        return consumer.stored >= total

    consumer.run(should_stop)


def _pending(bus: InMemoryEventBus) -> list[BusMessage]:
    return bus.read_pending(GROUP, CONSUMER, count=1000)


def _publish(bus: InMemoryEventBus, events: Sequence[TrafficEvent]) -> None:
    for event in events:
        bus.publish(event)


def test_events_are_stored_in_order_and_acknowledged(
    bus: FaultyBus,
    store: SqliteEventStore,
    db_path: Path,
    make_event: MakeEvent,
    stored_events: StoredEvents,
) -> None:
    events = [make_event(n) for n in range(1, 6)]
    _publish(bus, events)
    consumer = _consumer(bus, store)
    _run_until_stored(consumer, 5)
    assert stored_events(db_path) == events
    assert (consumer.stored, consumer.duplicates) == (5, 0)
    assert _pending(bus) == []


def test_crash_before_the_commit_loses_nothing(
    bus: FaultyBus,
    store: SqliteEventStore,
    db_path: Path,
    make_event: MakeEvent,
    stored_events: StoredEvents,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [make_event(n) for n in range(1, 4)]
    _publish(bus, events)

    def crash(_: Sequence[TrafficEvent]) -> int:
        raise Crash

    with monkeypatch.context() as patch:
        patch.setattr(store, "add", crash)
        with pytest.raises(Crash):
            _consumer(bus, store).run()
    assert stored_events(db_path) == []
    assert len(_pending(bus)) == 2

    restarted = _consumer(bus, store)
    _run_until_stored(restarted, 3)
    assert stored_events(db_path) == events
    assert restarted.duplicates == 0
    assert _pending(bus) == []


def test_crash_between_commit_and_ack_duplicates_nothing(
    bus: FaultyBus,
    store: SqliteEventStore,
    db_path: Path,
    make_event: MakeEvent,
    stored_events: StoredEvents,
) -> None:
    events = [make_event(n) for n in range(1, 4)]
    _publish(bus, events)

    bus.fail_before_ack = Crash()
    with pytest.raises(Crash):
        _consumer(bus, store).run()
    assert stored_events(db_path) == events[:2]
    assert len(_pending(bus)) == 2

    restarted = _consumer(bus, store)
    _run_until_stored(restarted, 1)
    assert stored_events(db_path) == events
    assert (restarted.stored, restarted.duplicates) == (1, 2)
    assert _pending(bus) == []


@pytest.mark.parametrize("fault", ["fail_create_group", "lose_read_reply", "fail_before_ack"])
def test_bus_error_is_retried_without_a_restart(
    fault: str,
    bus: FaultyBus,
    store: SqliteEventStore,
    db_path: Path,
    make_event: MakeEvent,
    stored_events: StoredEvents,
) -> None:
    events = [make_event(n) for n in range(1, 6)]
    _publish(bus, events)
    setattr(bus, fault, EventBusError("connection lost"))
    sleeps: list[float] = []
    consumer = _consumer(bus, store, sleeps)
    _run_until_stored(consumer, 5)
    assert stored_events(db_path) == events
    assert consumer.duplicates == (2 if fault == "fail_before_ack" else 0)
    assert sleeps == [RETRY_SECONDS]
    assert _pending(bus) == []


def test_missing_group_is_created_again(
    bus: FaultyBus,
    store: SqliteEventStore,
    db_path: Path,
    make_event: MakeEvent,
    stored_events: StoredEvents,
) -> None:
    consumer = _consumer(bus, store)
    _publish(bus, [make_event(1)])
    consumer.recover()
    consumer.read_new()

    bus.forget_group(GROUP)  # as if the stream was deleted in Redis
    _publish(bus, [make_event(2)])
    with pytest.raises(UnknownGroupError):
        consumer.read_new()
    _run_until_stored(consumer, 2)
    assert stored_events(db_path) == [make_event(1), make_event(2)]


def test_group_lost_while_running_is_recovered(
    bus: FaultyBus,
    store: SqliteEventStore,
    db_path: Path,
    make_event: MakeEvent,
    stored_events: StoredEvents,
) -> None:
    _publish(bus, [make_event(1)])
    bus.lose_read_reply = UnknownGroupError("Consumer group 'storage' does not exist")
    sleeps: list[float] = []
    _run_until_stored(_consumer(bus, store, sleeps), 1)
    assert stored_events(db_path) == [make_event(1)]
    assert sleeps == [RETRY_SECONDS]


def test_storage_error_stops_the_consumer_and_keeps_events_pending(
    bus: FaultyBus,
    store: SqliteEventStore,
    make_event: MakeEvent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish(bus, [make_event(1)])

    def disk_full(_: Sequence[TrafficEvent]) -> int:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(store, "add", disk_full)
    with pytest.raises(sqlite3.OperationalError):
        _consumer(bus, store).run()
    assert len(_pending(bus)) == 1
