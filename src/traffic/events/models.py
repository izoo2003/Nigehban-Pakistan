"""Typed traffic event objects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    LINE_CROSSING = "line_crossing"
    WRONG_WAY = "wrong_way"
    OVERSPEED = "overspeed"


@dataclass(frozen=True)
class TrafficEvent:
    """One deduplicated traffic incident emitted by the analytics pipeline."""

    event_id: str
    event_type: EventType
    track_id: int
    class_name: str
    timestamp_s: float
    frame_index: int
    evidence_frame: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "type": self.event_type.value,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "timestamp_s": round(float(self.timestamp_s), 3),
            "frame_index": self.frame_index,
            "evidence_frame": self.evidence_frame,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrafficEvent:
        details = data.get("details", {})
        if not isinstance(details, Mapping):
            raise TypeError("TrafficEvent.details must be a mapping")
        return cls(
            event_id=str(data["event_id"]),
            event_type=EventType(str(data["type"])),
            track_id=int(data["track_id"]),
            class_name=str(data["class_name"]),
            timestamp_s=float(data["timestamp_s"]),
            frame_index=int(data["frame_index"]),
            evidence_frame=(
                None if data.get("evidence_frame") is None else str(data["evidence_frame"])
            ),
            details=dict(details),
        )
