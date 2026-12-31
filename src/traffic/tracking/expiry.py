"""Decide when a finished track ID can be forgotten."""

from __future__ import annotations

from collections.abc import Mapping


def expired_track_ids(
    last_seen_s: Mapping[int, float],
    now_s: float,
    lost_track_seconds: float,
) -> tuple[int, ...]:
    """Return IDs unseen for longer than the tracker lost-track window.

    ByteTrack can revive an ID until `lost_track_seconds` elapses, so dropping
    sooner would break counting across a short occlusion.
    """
    if lost_track_seconds < 0:
        raise ValueError(
            f"lost_track_seconds must be >= 0, got {lost_track_seconds!r}"
        )
    return tuple(
        track_id
        for track_id, seen_s in last_seen_s.items()
        if now_s - seen_s > lost_track_seconds
    )
