"""Time-bucket counts. No FastAPI, model or video needed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from traffic.api.counts import bucket_counts, bucket_start
from traffic.events.models import EventType, TrafficEvent

MakeEvent = Callable[[int], TrafficEvent]


def test_bucket_start_aligns_to_the_utc_window() -> None:
    moment = datetime(2026, 12, 29, 10, 1, 30, tzinfo=UTC)
    assert bucket_start(moment, 60) == datetime(2026, 12, 29, 10, 1, tzinfo=UTC)


def test_empty_events_without_a_range_give_no_buckets() -> None:
    assert bucket_counts([], 60) == []


def test_events_in_one_minute_share_a_bucket(make_event: MakeEvent) -> None:
    first = make_event(1)
    second = replace(
        make_event(2),
        class_name="car",
        details={"direction": "rightward"},
        emitted_at=first.emitted_at + timedelta(seconds=20),
    )
    buckets = bucket_counts([first, second], 60)
    assert len(buckets) == 1
    assert buckets[0].total == 2
    assert buckets[0].by_class == {"car": 1, "rickshaw": 1}
    assert buckets[0].by_direction == {"leftward": 1, "rightward": 1}


def test_gap_between_events_is_an_empty_bucket(make_event: MakeEvent) -> None:
    first = replace(
        make_event(1), emitted_at=datetime(2026, 12, 29, 10, 0, 10, tzinfo=UTC)
    )
    later = replace(
        make_event(2), emitted_at=datetime(2026, 12, 29, 10, 2, 10, tzinfo=UTC)
    )
    buckets = bucket_counts([first, later], 60)
    assert [bucket.total for bucket in buckets] == [1, 0, 1]
    assert buckets[1].by_class == {}
    assert buckets[1].start == datetime(2026, 12, 29, 10, 1, tzinfo=UTC)


def test_requested_range_keeps_leading_and_trailing_zeros(make_event: MakeEvent) -> None:
    event = replace(
        make_event(1), emitted_at=datetime(2026, 12, 29, 10, 1, 5, tzinfo=UTC)
    )
    buckets = bucket_counts(
        [event],
        60,
        start=datetime(2026, 12, 29, 10, 0, tzinfo=UTC),
        end=datetime(2026, 12, 29, 10, 2, 59, tzinfo=UTC),
    )
    assert [bucket.total for bucket in buckets] == [0, 1, 0]


def test_events_without_direction_are_omitted_from_by_direction(
    make_event: MakeEvent,
) -> None:
    event = replace(
        make_event(1),
        event_type=EventType.OVERSPEED,
        details={"speed_kmh": 71.0},
    )
    buckets = bucket_counts([event], 60)
    assert buckets[0].by_direction == {}
    assert buckets[0].by_class == {"rickshaw": 1}


def test_bucket_seconds_must_be_positive(make_event: MakeEvent) -> None:
    with pytest.raises(ValueError, match="bucket_seconds"):
        bucket_counts([make_event(1)], 0)
