"""Time-bucket event counts. No FastAPI, SQLite, model or video needed."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from traffic.events.models import TrafficEvent


@dataclass(frozen=True)
class CountBucket:
    """One time window of event totals."""

    start: datetime
    end: datetime
    total: int
    by_class: dict[str, int]
    by_direction: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "total": self.total,
            "by_class": dict(self.by_class),
            "by_direction": dict(self.by_direction),
        }


def bucket_start(moment: datetime, bucket_seconds: int) -> datetime:
    """Return the UTC start of the bucket that contains `moment`."""
    if bucket_seconds < 1:
        raise ValueError(f"bucket_seconds must be >= 1, got {bucket_seconds}")
    epoch = int(_as_utc(moment).timestamp())
    aligned = epoch - (epoch % bucket_seconds)
    return datetime.fromtimestamp(aligned, tz=UTC)


def bucket_counts(
    events: Sequence[TrafficEvent],
    bucket_seconds: int,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[CountBucket]:
    """Group events into fixed UTC buckets on `emitted_at`.

    Empty buckets between the first and last included time are kept as zeros.
    If there are no events and no full `start`/`end` range, the result is empty.
    """
    if bucket_seconds < 1:
        raise ValueError(f"bucket_seconds must be >= 1, got {bucket_seconds}")

    times = [_as_utc(event.emitted_at) for event in events]
    range_start = _as_utc(start) if start is not None else (min(times) if times else None)
    range_end = _as_utc(end) if end is not None else (max(times) if times else None)
    if range_start is None or range_end is None or range_end < range_start:
        return []

    step = timedelta(seconds=bucket_seconds)
    first = bucket_start(range_start, bucket_seconds)
    last = bucket_start(range_end, bucket_seconds)
    grouped: dict[datetime, list[TrafficEvent]] = {}
    cursor = first
    while cursor <= last:
        grouped[cursor] = []
        cursor += step

    for event in events:
        key = bucket_start(event.emitted_at, bucket_seconds)
        if key in grouped:
            grouped[key].append(event)

    buckets: list[CountBucket] = []
    for key, members in grouped.items():
        by_class = Counter(event.class_name for event in members)
        by_direction: Counter[str] = Counter()
        for event in members:
            direction = event.details.get("direction")
            if isinstance(direction, str) and direction:
                by_direction[direction] += 1
        buckets.append(
            CountBucket(
                start=key,
                end=key + step,
                total=len(members),
                by_class=dict(sorted(by_class.items())),
                by_direction=dict(sorted(by_direction.items())),
            )
        )
    return buckets


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)
