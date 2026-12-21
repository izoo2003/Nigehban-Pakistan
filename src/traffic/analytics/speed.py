"""Per-track speed estimation in road meters using source video timestamps."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import median

from traffic.analytics.line import Point

_MPS_TO_KMH = 3.6
_WINDOW_EPS_S = 1e-6


@dataclass(frozen=True)
class SpeedReading:
    """Speed estimate for one track on one frame."""

    track_id: int
    speed_kmh: float
    raw_kmh: float
    displacement_m: float
    dt_s: float
    world_point: Point


@dataclass
class _TrackSpeedState:
    samples: deque[tuple[float, Point]] = field(default_factory=deque)
    smoothed_kmh: float | None = None
    history_kmh: list[float] = field(default_factory=list)


class SpeedEstimator:
    """Estimates per-track speed over a rolling real-time window.

    Source timestamps are multiplied by `time_scale` so a sped-up clip is
    measured on the real clock (`real_time = video_time * time_scale`). Frame
    skipping (stride 1, 2, 3...) still does not distort speed. A reading is
    emitted only after the window is full. Displacements below
    `min_displacement_m` over the window are treated as stationary jitter
    (0.0 km/h), and implausible spikes above `max_plausible_kmh` (e.g. an ID
    switch) are rejected.
    """

    def __init__(
        self,
        window_seconds: float = 0.8,
        min_samples: int = 3,
        min_displacement_m: float = 0.5,
        max_plausible_kmh: float = 140.0,
        smoothing_alpha: float = 0.35,
        time_scale: float = 1.0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds!r}")
        if min_samples < 2:
            raise ValueError(f"min_samples must be >= 2, got {min_samples!r}")
        if min_displacement_m < 0:
            raise ValueError(f"min_displacement_m must be >= 0, got {min_displacement_m!r}")
        if max_plausible_kmh <= 0:
            raise ValueError(f"max_plausible_kmh must be > 0, got {max_plausible_kmh!r}")
        if not 0 < smoothing_alpha <= 1:
            raise ValueError(f"smoothing_alpha must be in (0, 1], got {smoothing_alpha!r}")
        if time_scale <= 0:
            raise ValueError(f"time_scale must be > 0, got {time_scale!r}")

        self._window_seconds = float(window_seconds)
        self._min_samples = int(min_samples)
        self._min_displacement_m = float(min_displacement_m)
        self._max_plausible_kmh = float(max_plausible_kmh)
        self._alpha = float(smoothing_alpha)
        self._time_scale = float(time_scale)
        self._states: dict[int, _TrackSpeedState] = {}

    def update(
        self, projected_tracks: Mapping[int, Point], timestamp_s: float
    ) -> dict[int, SpeedReading]:
        """Update track histories with projected road coordinates `(x_m, y_m)`.

        Returns a reading for each track that has enough samples and a valid
        non-spike speed estimate on this frame.
        """
        readings: dict[int, SpeedReading] = {}
        real_now = float(timestamp_s) * self._time_scale
        cutoff = real_now - self._window_seconds

        for track_id, world_point in projected_tracks.items():
            state = self._states.setdefault(track_id, _TrackSpeedState())
            if state.samples and real_now <= state.samples[-1][0]:
                continue
            state.samples.append((real_now, world_point))

            # Keep one anchor sample at or just before the window start so dt stays near window_seconds.
            while len(state.samples) >= 2 and state.samples[1][0] <= cutoff:
                state.samples.popleft()

            if len(state.samples) < self._min_samples:
                continue

            t0, p0 = state.samples[0]
            dt = real_now - t0
            if dt <= 0:
                continue
            if dt + _WINDOW_EPS_S < self._window_seconds:
                continue

            dist_m = math.hypot(world_point[0] - p0[0], world_point[1] - p0[1])
            if dist_m < self._min_displacement_m:
                raw_kmh = 0.0
            else:
                raw_kmh = (dist_m / dt) * _MPS_TO_KMH
                if raw_kmh > self._max_plausible_kmh:
                    # Reject teleport/ID-switch spike; carry forward previous smoothed value if any.
                    if state.smoothed_kmh is not None:
                        readings[track_id] = SpeedReading(
                            track_id=track_id,
                            speed_kmh=state.smoothed_kmh,
                            raw_kmh=state.smoothed_kmh,
                            displacement_m=dist_m,
                            dt_s=dt,
                            world_point=world_point,
                        )
                    continue

            if state.smoothed_kmh is None:
                smoothed = raw_kmh
            else:
                smoothed = self._alpha * raw_kmh + (1.0 - self._alpha) * state.smoothed_kmh

            state.smoothed_kmh = smoothed
            state.history_kmh.append(smoothed)
            readings[track_id] = SpeedReading(
                track_id=track_id,
                speed_kmh=smoothed,
                raw_kmh=raw_kmh,
                displacement_m=dist_m,
                dt_s=dt,
                world_point=world_point,
            )

        return readings

    def drop_track(self, track_id: int) -> None:
        """Forget a track's speed samples, for example after it leaves the calibrated road."""
        self._states.pop(track_id, None)

    def track_median_kmh(self, track_id: int) -> float | None:
        """Median smoothed speed observed for a track over its lifetime."""
        state = self._states.get(track_id)
        if state is None or not state.history_kmh:
            return None
        return float(median(state.history_kmh))

    def all_track_medians(self) -> dict[int, float]:
        """Map `track_id -> median km/h` for every track with at least one reading."""
        return {
            track_id: float(median(state.history_kmh))
            for track_id, state in self._states.items()
            if state.history_kmh
        }
