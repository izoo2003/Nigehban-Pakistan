"""One suite for every EventBus implementation, plus a few Redis-only checks."""

from __future__ import annotations

import logging
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from traffic.config import EventBusConfig
from traffic.events import redis_bus
from traffic.events.bus import BusMessage, EventBus, EventBusError, UnknownGroupError
from traffic.events.bus_factory import create_event_bus, resolve_redis_url
from traffic.events.kafka_bus import KafkaEventBus
from traffic.events.memory_bus import InMemoryEventBus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.redis_bus import RedisStreamsEventBus

GROUP = "storage"
MakeBus = Callable[[int], EventBus]


def _event(number: int) -> TrafficEvent:
    return TrafficEvent(
        event_id=f"cam1:run1:line_crossing:{number}:leftward",
        camera_id="cam1",
        run_id="run1",
        emitted_at=datetime(2026, 12, 29, 10, 0, number, tzinfo=UTC),
        event_type=EventType.LINE_CROSSING,
        track_id=number,
        class_name="rickshaw",
        timestamp_s=1.5 * number,
        frame_index=45 * number,
        details={"direction": "leftward", "speed_kmh": 21.4},
    )


def _tracks(messages: list[BusMessage]) -> list[int]:
    return [message.event.track_id for message in messages]


def _publish(bus: EventBus, count: int) -> list[str]:
    return [bus.publish(_event(number)) for number in range(1, count + 1)]


@pytest.fixture(params=["memory", "redis", "kafka"])
def make_bus(request: pytest.FixtureRequest) -> Iterator[MakeBus]:
    """Build the bus under test with a chosen max_length."""
    opened: list[EventBus] = []

    def build(max_length: int) -> EventBus:
        bus: EventBus
        if request.param == "memory":
            bus = InMemoryEventBus(max_length)
        elif request.param == "redis":
            url = request.getfixturevalue("redis_url")
            stream = request.getfixturevalue("redis_stream")
            bus = RedisStreamsEventBus(url, stream, max_length)
        else:
            bootstrap = request.getfixturevalue("kafka_bootstrap")
            stream = request.getfixturevalue("kafka_stream")
            bus = KafkaEventBus(bootstrap, stream, max_length)
        opened.append(bus)
        return bus

    if request.param == "redis":
        request.getfixturevalue("redis_stream")
    if request.param == "kafka":
        request.getfixturevalue("kafka_stream")
    yield build
    for bus in opened:
        bus.close()


@pytest.fixture
def bus(make_bus: MakeBus) -> EventBus:
    bus = make_bus(1000)
    bus.create_group(GROUP)
    return bus


# --- Shared behaviour: every test below runs on both implementations ---


def test_ping_succeeds_when_the_bus_is_reachable(bus: EventBus) -> None:
    bus.ping()


def test_published_events_are_read_back_equal_and_in_order(bus: EventBus) -> None:
    ids = _publish(bus, 3)
    messages = bus.read(GROUP, "c1", count=10, block_ms=0)
    assert [message.event for message in messages] == [_event(1), _event(2), _event(3)]
    assert [message.message_id for message in messages] == ids
    assert len(set(ids)) == 3


def test_read_returns_at_most_count_and_continues(bus: EventBus) -> None:
    _publish(bus, 5)
    assert _tracks(bus.read(GROUP, "c1", count=2, block_ms=0)) == [1, 2]
    assert _tracks(bus.read(GROUP, "c1", count=10, block_ms=0)) == [3, 4, 5]
    assert bus.read(GROUP, "c1", count=10, block_ms=0) == []


def test_two_groups_each_receive_every_event(bus: EventBus) -> None:
    bus.create_group("dashboard")
    _publish(bus, 3)
    assert _tracks(bus.read(GROUP, "c1", count=10, block_ms=0)) == [1, 2, 3]
    assert _tracks(bus.read("dashboard", "c1", count=10, block_ms=0)) == [1, 2, 3]


def test_consumers_in_one_group_share_events_without_overlap(bus: EventBus) -> None:
    _publish(bus, 4)
    first = _tracks(bus.read(GROUP, "c1", count=2, block_ms=0))
    second = _tracks(bus.read(GROUP, "c2", count=10, block_ms=0))
    assert first == [1, 2]
    assert second == [3, 4]


def test_unacknowledged_events_stay_pending(bus: EventBus) -> None:
    _publish(bus, 3)
    messages = bus.read(GROUP, "c1", count=10, block_ms=0)
    assert bus.ack(GROUP, [messages[1].message_id]) == 1

    pending = bus.read_pending(GROUP, "c1", count=10)
    assert pending == [messages[0], messages[2]]
    assert bus.read_pending(GROUP, "c1", count=1) == [messages[0]]
    assert bus.read_pending(GROUP, "c2", count=10) == []

    assert bus.ack(GROUP, [message.message_id for message in pending]) == 2
    assert bus.read_pending(GROUP, "c1", count=10) == []


def test_ack_counts_only_messages_that_were_pending(bus: EventBus) -> None:
    _publish(bus, 1)
    message_id = bus.read(GROUP, "c1", count=1, block_ms=0)[0].message_id
    assert bus.ack(GROUP, []) == 0
    assert bus.ack("missing", [message_id]) == 0
    assert bus.ack(GROUP, [message_id]) == 1
    assert bus.ack(GROUP, [message_id]) == 0


def test_new_group_sees_events_published_before_it_existed(make_bus: MakeBus) -> None:
    bus = make_bus(1000)
    _publish(bus, 2)
    bus.create_group(GROUP)
    assert _tracks(bus.read(GROUP, "c1", count=10, block_ms=0)) == [1, 2]


def test_latest_group_skips_events_published_before_it_existed(
    make_bus: MakeBus,
) -> None:
    bus = make_bus(1000)
    _publish(bus, 2)
    bus.create_group("dashboard", start="latest")
    assert bus.read("dashboard", "c1", count=10, block_ms=0) == []
    bus.publish(_event(3))
    assert _tracks(bus.read("dashboard", "c1", count=10, block_ms=0)) == [3]


def test_invalid_group_start_is_rejected(make_bus: MakeBus) -> None:
    bus = make_bus(1000)
    with pytest.raises(ValueError, match="start"):
        bus.create_group(GROUP, start="middle")  # type: ignore[arg-type]


def test_creating_a_latest_group_again_keeps_its_position(make_bus: MakeBus) -> None:
    bus = make_bus(1000)
    bus.create_group("dashboard", start="latest")
    bus.publish(_event(1))
    bus.read("dashboard", "c1", count=1, block_ms=0)
    bus.create_group("dashboard", start="oldest")
    bus.publish(_event(2))
    assert _tracks(bus.read_pending("dashboard", "c1", count=10)) == [1]
    assert _tracks(bus.read("dashboard", "c1", count=10, block_ms=0)) == [2]


def test_creating_a_group_again_keeps_its_position(bus: EventBus) -> None:
    _publish(bus, 2)
    bus.read(GROUP, "c1", count=1, block_ms=0)
    bus.create_group(GROUP)
    assert _tracks(bus.read_pending(GROUP, "c1", count=10)) == [1]
    assert _tracks(bus.read(GROUP, "c1", count=10, block_ms=0)) == [2]


def test_reading_an_unknown_group_raises(bus: EventBus) -> None:
    with pytest.raises(UnknownGroupError):
        bus.read("missing", "c1", count=1, block_ms=0)
    with pytest.raises(UnknownGroupError):
        bus.read_pending("missing", "c1", count=1)


def test_invalid_read_arguments_are_rejected(bus: EventBus) -> None:
    with pytest.raises(ValueError, match="count"):
        bus.read(GROUP, "c1", count=0, block_ms=0)
    with pytest.raises(ValueError, match="block_ms"):
        bus.read(GROUP, "c1", count=1, block_ms=-1)
    with pytest.raises(ValueError, match="count"):
        bus.read_pending(GROUP, "c1", count=0)


def test_empty_read_with_zero_block_returns_immediately(bus: EventBus) -> None:
    started = time.monotonic()
    assert bus.read(GROUP, "c1", count=1, block_ms=0) == []
    assert time.monotonic() - started < 0.5


def test_empty_blocking_read_waits_then_gives_up(bus: EventBus) -> None:
    started = time.monotonic()
    assert bus.read(GROUP, "c1", count=1, block_ms=300) == []
    assert 0.25 <= time.monotonic() - started < 1.5


def test_blocking_read_wakes_when_an_event_arrives(bus: EventBus) -> None:
    timer = threading.Timer(0.2, bus.publish, args=[_event(7)])
    started = time.monotonic()
    timer.start()
    messages = bus.read(GROUP, "c1", count=1, block_ms=5000)
    elapsed = time.monotonic() - started
    timer.join()
    assert _tracks(messages) == [7]
    assert elapsed < 2.0


def test_max_length_drops_the_oldest_events(make_bus: MakeBus) -> None:
    bus = make_bus(3)
    _publish(bus, 5)
    bus.create_group(GROUP)
    assert _tracks(bus.read(GROUP, "c1", count=10, block_ms=0)) == [3, 4, 5]


def test_dropped_pending_events_are_logged_and_cleared(
    make_bus: MakeBus, caplog: pytest.LogCaptureFixture
) -> None:
    bus = make_bus(2)
    bus.create_group(GROUP)
    for number in range(1, 5):
        bus.publish(_event(number))
        bus.read(GROUP, "c1", count=1, block_ms=0)

    # Events 1 and 2 are gone. count=1 checks that they do not hide event 3.
    with caplog.at_level(logging.WARNING):
        assert _tracks(bus.read_pending(GROUP, "c1", count=1)) == [3]
    assert "dropped by max_length" in caplog.text

    caplog.clear()
    assert _tracks(bus.read_pending(GROUP, "c1", count=10)) == [3, 4]
    assert caplog.text == ""


def test_max_length_must_be_positive(make_bus: MakeBus) -> None:
    with pytest.raises(ValueError, match="max_length"):
        make_bus(0)


# --- Redis only ---


def test_redis_pending_events_survive_a_reconnect(
    redis_url: str, redis_stream: str
) -> None:
    first = RedisStreamsEventBus(redis_url, redis_stream, 1000)
    first.create_group(GROUP)
    _publish(first, 3)
    read = first.read(GROUP, "c1", count=2, block_ms=0)
    first.ack(GROUP, [read[0].message_id])
    first.close()

    second = RedisStreamsEventBus(redis_url, redis_stream, 1000)
    try:
        second.create_group(GROUP)
        assert second.read_pending(GROUP, "c1", count=10) == [read[1]]
        assert _tracks(second.read(GROUP, "c1", count=10, block_ms=0)) == [3]
    finally:
        second.close()


def test_redis_can_block_longer_than_the_socket_timeout(
    redis_url: str, redis_stream: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redis_bus, "_SOCKET_TIMEOUT_S", 0.5)
    monkeypatch.setattr(redis_bus, "_MAX_BLOCK_MS", 200)
    bus = RedisStreamsEventBus(redis_url, redis_stream, 1000)
    try:
        bus.create_group(GROUP)
        started = time.monotonic()
        assert bus.read(GROUP, "c1", count=1, block_ms=1000) == []
        assert time.monotonic() - started >= 0.95
    finally:
        bus.close()


# --- No server needed: the client connects on first use ---


def test_unreachable_kafka_raises_event_bus_error() -> None:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    bus = KafkaEventBus(f"127.0.0.1:{port}", "unused", 10)
    try:
        with pytest.raises(EventBusError):
            bus.ping()
        with pytest.raises(EventBusError):
            bus.publish(_event(1))
    finally:
        bus.close()


def test_unreachable_redis_raises_event_bus_error() -> None:
    with socket.socket() as free:  # ask the OS for a port nobody listens on
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    bus = RedisStreamsEventBus(f"redis://127.0.0.1:{port}/0", "unused", 10)
    try:
        with pytest.raises(EventBusError):
            bus.ping()
        with pytest.raises(EventBusError):
            bus.publish(_event(1))
    finally:
        bus.close()


@pytest.fixture
def bus_config() -> EventBusConfig:
    return EventBusConfig(
        backend="memory",
        redis_url="redis://from-yaml:6379/0",
        kafka_bootstrap="127.0.0.1:9092",
        stream="traffic:events",
        max_length=10,
        publish_retry_seconds=10.0,
    )


def test_factory_builds_the_configured_backend(bus_config: EventBusConfig) -> None:
    assert isinstance(create_event_bus(bus_config), InMemoryEventBus)
    redis_backend = create_event_bus(replace(bus_config, backend="redis"))
    assert isinstance(redis_backend, RedisStreamsEventBus)
    redis_backend.close()
    kafka_backend = create_event_bus(replace(bus_config, backend="kafka"))
    assert isinstance(kafka_backend, KafkaEventBus)
    kafka_backend.close()
    with pytest.raises(ValueError, match="nats"):
        create_event_bus(replace(bus_config, backend="nats"))


def test_redis_url_environment_variable_wins(
    bus_config: EventBusConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert resolve_redis_url(bus_config) == "redis://from-yaml:6379/0"
    monkeypatch.setenv("REDIS_URL", "redis://from-env:6379/0")
    assert resolve_redis_url(bus_config) == "redis://from-env:6379/0"
