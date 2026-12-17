"""Summarise track lifetimes to spot broken IDs."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from traffic.tracking.tracker import Track


@dataclass
class TrackLife:
    track_id: int
    first_s: float
    last_s: float
    frames: int = 1
    classes: Counter[str] = field(default_factory=Counter)

    @property
    def duration_s(self) -> float:
        return self.last_s - self.first_s

    @property
    def main_class(self) -> str:
        return self.classes.most_common(1)[0][0] if self.classes else "unknown"


@dataclass(frozen=True)
class TrackSummary:
    unique_ids: int
    median_duration_s: float
    short_tracks: int
    longest: tuple[TrackLife, ...]


class TrackStats:
    def __init__(self) -> None:
        self._lives: dict[int, TrackLife] = {}

    def update(self, tracks: Sequence[Track], timestamp_s: float) -> None:
        for track in tracks:
            life = self._lives.get(track.track_id)
            if life is None:
                life = TrackLife(track.track_id, timestamp_s, timestamp_s, frames=0)
                self._lives[track.track_id] = life
            life.last_s = timestamp_s
            life.frames += 1
            life.classes[track.detection.class_name] += 1

    def summary(self, short_track_seconds: float, top: int = 5) -> TrackSummary:
        lives = list(self._lives.values())
        if not lives:
            return TrackSummary(0, 0.0, 0, ())
        durations = [life.duration_s for life in lives]
        longest = sorted(lives, key=lambda life: life.duration_s, reverse=True)[:top]
        return TrackSummary(
            unique_ids=len(lives),
            median_duration_s=statistics.median(durations),
            short_tracks=sum(d < short_track_seconds for d in durations),
            longest=tuple(longest),
        )
