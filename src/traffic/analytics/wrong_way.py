"""Lane-polygon wrong-way detection with N-consistent-frame filtering."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from traffic.analytics.line import Point, side

_EPS = 1e-9


@dataclass(frozen=True)
class LaneZone:
    """A lane polygon and its allowed travel direction unit vector."""

    name: str
    polygon: tuple[Point, ...]
    allowed_direction: Point

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LaneZone.name must be non-empty")
        if len(self.polygon) < 3:
            raise ValueError(f"LaneZone '{self.name}' needs at least 3 polygon points")
        dx, dy = self.allowed_direction
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            raise ValueError(f"LaneZone '{self.name}' allowed_direction must be non-zero")
        object.__setattr__(self, "allowed_direction", (dx / norm, dy / norm))


@dataclass(frozen=True)
class WrongWayObservation:
    """Per-frame track position for wrong-way checks.

    `lane_point` is checked against each lane's polygon (e.g. image pixels).
    `motion_point` is used to measure displacement and direction (e.g. road meters).
    In synthetic unit tests both can be in the same coordinate space.
    """

    track_id: int
    class_name: str
    lane_point: Point
    motion_point: Point


@dataclass(frozen=True)
class WrongWayAlert:
    """Raised once per `(track_id, lane_name)` when a vehicle consistently opposes traffic."""

    track_id: int
    class_name: str
    lane_name: str
    timestamp_s: float
    streak_frames: int
    opposing_distance_m: float
    heading_cos: float


@dataclass
class _TrackState:
    anchor_motion: Point
    classes: Counter[str]
    lane_name: str | None = None
    streak: int = 0
    opposing_distance_m: float = 0.0
    alerted_lanes: set[str] = field(default_factory=set)


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Return True when `point` lies inside or on the boundary of `polygon`."""
    if len(polygon) < 3:
        return False
    px, py = point
    inside = False
    count = len(polygon)
    for idx in range(count):
        a = polygon[idx]
        b = polygon[(idx + 1) % count]
        if _point_on_segment(a, b, point):
            return True
        ax, ay = a
        bx, by = b
        crosses_y = (ay > py) != (by > py)
        if crosses_y:
            intersect_x = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < intersect_x:
                inside = not inside
    return inside


class WrongWayDetector:
    """Flags tracks moving against a lane's allowed direction for N consistent steps.

    Steps shorter than `min_step_m` are ignored without moving the comparison
    anchor, so stationary or jittering vehicles never accumulate wrong-way frames
    while genuinely moving vehicles accumulate displacement reliably.
    """

    def __init__(
        self,
        lanes: Sequence[LaneZone],
        min_consecutive_frames: int = 5,
        min_step_m: float = 0.15,
        min_total_distance_m: float = 1.5,
        opposing_cos_threshold: float = -0.5,
    ) -> None:
        if not lanes:
            raise ValueError("WrongWayDetector requires at least one LaneZone")
        if min_consecutive_frames < 1:
            raise ValueError(
                f"min_consecutive_frames must be >= 1, got {min_consecutive_frames!r}"
            )
        if min_step_m < 0:
            raise ValueError(f"min_step_m must be >= 0, got {min_step_m!r}")
        if min_total_distance_m < 0:
            raise ValueError(
                f"min_total_distance_m must be >= 0, got {min_total_distance_m!r}"
            )
        if not -1.0 < opposing_cos_threshold < 0.0:
            raise ValueError(
                "opposing_cos_threshold must be between -1 and 0, "
                f"got {opposing_cos_threshold!r}"
            )

        self._lanes = tuple(lanes)
        self._min_consecutive = int(min_consecutive_frames)
        self._min_step_m = float(min_step_m)
        self._min_total_distance_m = float(min_total_distance_m)
        self._opposing_cos_threshold = float(opposing_cos_threshold)
        self._states: dict[int, _TrackState] = {}
        self.alerts: list[WrongWayAlert] = []

    @property
    def flagged_track_ids(self) -> set[int]:
        return {alert.track_id for alert in self.alerts}

    def drop_track(self, track_id: int) -> None:
        """Forget one track's motion state. Past alerts stay flagged."""
        self._states.pop(track_id, None)

    def update(
        self, observations: Sequence[WrongWayObservation], timestamp_s: float
    ) -> list[WrongWayAlert]:
        """Process one frame of track observations; return newly raised alerts."""
        fresh: list[WrongWayAlert] = []
        for obs in observations:
            lane = self._find_lane(obs.lane_point)
            state = self._states.get(obs.track_id)
            if state is None:
                self._states[obs.track_id] = _TrackState(
                    anchor_motion=obs.motion_point,
                    classes=Counter([obs.class_name]),
                    lane_name=lane.name if lane is not None else None,
                )
                continue

            state.classes[obs.class_name] += 1

            if lane is None:
                state.lane_name = None
                state.streak = 0
                state.opposing_distance_m = 0.0
                state.anchor_motion = obs.motion_point
                continue

            if state.lane_name != lane.name:
                state.lane_name = lane.name
                state.streak = 0
                state.opposing_distance_m = 0.0
                state.anchor_motion = obs.motion_point
                continue

            dx = obs.motion_point[0] - state.anchor_motion[0]
            dy = obs.motion_point[1] - state.anchor_motion[1]
            step = math.hypot(dx, dy)
            if step < self._min_step_m or step == 0.0:
                # Stationary or sub-threshold jitter: hold anchor so stationary never triggers.
                continue

            ax, ay = lane.allowed_direction
            cos_theta = (dx * ax + dy * ay) / step
            state.anchor_motion = obs.motion_point

            if cos_theta <= self._opposing_cos_threshold:
                state.streak += 1
                state.opposing_distance_m += step
                if (
                    state.streak >= self._min_consecutive
                    and state.opposing_distance_m >= self._min_total_distance_m
                    and lane.name not in state.alerted_lanes
                ):
                    state.alerted_lanes.add(lane.name)
                    alert = WrongWayAlert(
                        track_id=obs.track_id,
                        class_name=state.classes.most_common(1)[0][0],
                        lane_name=lane.name,
                        timestamp_s=float(timestamp_s),
                        streak_frames=state.streak,
                        opposing_distance_m=state.opposing_distance_m,
                        heading_cos=cos_theta,
                    )
                    self.alerts.append(alert)
                    fresh.append(alert)
            else:
                state.streak = 0
                state.opposing_distance_m = 0.0

        return fresh

    def _find_lane(self, point: Point) -> LaneZone | None:
        for lane in self._lanes:
            if point_in_polygon(point, lane.polygon):
                return lane
        return None


def _point_on_segment(a: Point, b: Point, point: Point) -> bool:
    if abs(side(a, b, point)) > _EPS:
        return False
    return (
        min(a[0], b[0]) - _EPS <= point[0] <= max(a[0], b[0]) + _EPS
        and min(a[1], b[1]) - _EPS <= point[1] <= max(a[1], b[1]) + _EPS
    )
