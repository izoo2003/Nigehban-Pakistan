"""EventPublisher tests: a broken bus must never stop the pipeline."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from traffic.events.bus import EventBusError
from traffic.events.memory_bus import InMemoryEventBus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.publisher import EventPublisher


class FlakyBus(InMemoryEventBus):
    """A bus that can be switched off, and counts the calls that reach it."""

    def __init__(self) -> None:
        super().__init__(max_length=100)
        self.down = False
        self.calls = 0

    def publish(self, event: TrafficEvent) -> str:
        self.calls += 1
        if self.down:
            raise EventBusError("server is down")
        return super().publish(event)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _event(number: int) -> TrafficEvent:
    return TrafficEvent(
        event_id=f"cam1:run1:line_crossing:{number}:leftward",
        camera_id="cam1",
        run_id="run1",
        emitted_at=datetime(2026, 12, 29, tzinfo=UTC),
        event_type=EventType.LINE_CROSSING,
        track_id=number,
        class_name="car",
        timestamp_s=float(number),
        frame_index=number,
    )


def _stored(bus: InMemoryEventBus) -> list[int]:
    bus.create_group("check")
    messages = bus.read("check", "c1", count=100, block_ms=0)
    return [message.event.track_id for message in messages]


def test_events_reach_the_bus_and_are_counted() -> None:
    bus = FlakyBus()
    publisher = EventPublisher(bus, retry_seconds=10)
    assert publisher.publish(_event(1)) is True
    assert publisher.publish(_event(2)) is True
    assert (publisher.published, publisher.unpublished) == (2, 0)
    assert _stored(bus) == [1, 2]


def test_failure_is_counted_and_the_bus_is_skipped_until_the_retry_time() -> None:
    bus = FlakyBus()
    clock = FakeClock()
    publisher = EventPublisher(bus, retry_seconds=10, clock=clock)
    bus.down = True

    assert publisher.publish(_event(1)) is False
    clock.now += 9.9
    assert publisher.publish(_event(2)) is False
    assert bus.calls == 1  # event 2 never reached the bus
    assert (publisher.published, publisher.unpublished) == (0, 2)


def test_failed_retry_starts_a_new_wait() -> None:
    bus = FlakyBus()
    clock = FakeClock()
    publisher = EventPublisher(bus, retry_seconds=10, clock=clock)
    bus.down = True
    publisher.publish(_event(1))
    clock.now += 10
    publisher.publish(_event(2))
    clock.now += 5
    publisher.publish(_event(3))
    assert bus.calls == 2
    assert publisher.unpublished == 3


def test_publishing_resumes_after_the_bus_recovers() -> None:
    bus = FlakyBus()
    clock = FakeClock()
    publisher = EventPublisher(bus, retry_seconds=10, clock=clock)
    bus.down = True
    publisher.publish(_event(1))
    bus.down = False
    clock.now += 10

    assert publisher.publish(_event(2)) is True
    assert publisher.publish(_event(3)) is True
    assert (publisher.published, publisher.unpublished) == (2, 1)
    assert _stored(bus) == [2, 3]


def test_programming_errors_are_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(event: TrafficEvent) -> str:
        raise TypeError("bug")

    bus = FlakyBus()
    monkeypatch.setattr(bus, "publish", broken)
    with pytest.raises(TypeError):
        EventPublisher(bus, retry_seconds=10).publish(_event(1))
