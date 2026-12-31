"""Count each tracked vehicle once per direction when it crosses a line."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from traffic.analytics.line import Point, anchor, crossing_sign, segments_cross


class _Boxed(Protocol):
    xyxy: tuple[float, float, float, float]
    class_name: str


class _Tracked(Protocol):
    track_id: int
    detection: _Boxed


@dataclass(frozen=True)
class Crossing:
    track_id: int
    class_name: str
    direction: str
    timestamp_s: float


@dataclass
class _Memory:
    anchor: Point
    classes: Counter[str]
    counted: set[str] = field(default_factory=set)
    last_crossing_s: float | None = None


class LineCounter:
    """Turns a stream of tracks into per-class, per-direction crossings.

    The class on a crossing is the label that track has had most often, so one
    bad frame does not split a car into a truck. Each ID is counted once per
    direction: crossing back after `recount_cooldown_seconds` counts the other
    way, while sub-second box jitter across the line does not add another count.
    """

    def __init__(
        self,
        start: Point,
        end: Point,
        positive_direction: str,
        negative_direction: str,
        recount_cooldown_seconds: float = 0.0,
        time_scale: float = 1.0,
    ) -> None:
        if start == end:
            raise ValueError("counting line needs two different points")
        if recount_cooldown_seconds < 0:
            raise ValueError(
                f"recount_cooldown_seconds must be >= 0, got {recount_cooldown_seconds!r}"
            )
        if time_scale <= 0:
            raise ValueError(f"time_scale must be > 0, got {time_scale!r}")
        self._start = start
        self._end = end
        self._positive = positive_direction
        self._negative = negative_direction
        self._recount_cooldown_seconds = float(recount_cooldown_seconds)
        self._time_scale = float(time_scale)
        self._memory: dict[int, _Memory] = {}
        self.crossings: list[Crossing] = []

    def update(self, tracks: Sequence[_Tracked], timestamp_s: float) -> list[Crossing]:
        """Record crossings on this frame. Returns only the new ones."""
        fresh: list[Crossing] = []
        for track in tracks:
            point = anchor(track.detection.xyxy)
            name = track.detection.class_name
            memory = self._memory.get(track.track_id)
            if memory is None:
                self._memory[track.track_id] = _Memory(point, Counter([name]))
                continue
            memory.classes[name] += 1
            previous = memory.anchor
            memory.anchor = point
            if not segments_cross(previous, point, self._start, self._end):
                continue
            direction = self._direction(previous, point)
            if direction is None or direction in memory.counted:
                continue
            if memory.last_crossing_s is not None:
                elapsed_real_s = (timestamp_s - memory.last_crossing_s) * self._time_scale
                if elapsed_real_s < self._recount_cooldown_seconds:
                    continue
            memory.counted.add(direction)
            memory.last_crossing_s = timestamp_s
            crossing = Crossing(
                track_id=track.track_id,
                class_name=memory.classes.most_common(1)[0][0],
                direction=direction,
                timestamp_s=timestamp_s,
            )
            self.crossings.append(crossing)
            fresh.append(crossing)
        return fresh

    def totals(self) -> dict[tuple[str, str], int]:
        """`(class, direction)` → how many tracks crossed that way."""
        counts: Counter[tuple[str, str]] = Counter()
        for crossing in self.crossings:
            counts[(crossing.class_name, crossing.direction)] += 1
        return dict(counts)

    def drop_track(self, track_id: int) -> None:
        """Forget one track's last position. Past crossings stay in the totals."""
        self._memory.pop(track_id, None)

    def _direction(self, previous: Point, current: Point) -> str | None:
        sign = crossing_sign(self._start, self._end, previous, current)
        if sign > 0:
            return self._positive
        if sign < 0:
            return self._negative
        return None
