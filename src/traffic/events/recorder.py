"""Incident-level deduplication for traffic events."""

from __future__ import annotations

from typing import Any

from traffic.events.models import EventType, TrafficEvent


class EventRecorder:
    """Guarantees one `TrafficEvent` per `(event_type, track_id, incident_key)`."""

    def __init__(self) -> None:
        self._seen: set[tuple[EventType, int, str]] = set()
        self._events: list[TrafficEvent] = []

    @property
    def events(self) -> tuple[TrafficEvent, ...]:
        return tuple(self._events)

    def has_incident(
        self, event_type: EventType, track_id: int, incident_key: str
    ) -> bool:
        return (event_type, track_id, incident_key) in self._seen

    def record(
        self,
        *,
        event_type: EventType,
        track_id: int,
        class_name: str,
        timestamp_s: float,
        frame_index: int,
        incident_key: str,
        evidence_frame: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> TrafficEvent | None:
        """Record a new event, or return `None` if this incident was already emitted."""
        key = (event_type, int(track_id), incident_key)
        if key in self._seen:
            return None
        self._seen.add(key)
        event = TrafficEvent(
            event_id=f"{event_type.value}:{track_id}:{incident_key}",
            event_type=event_type,
            track_id=int(track_id),
            class_name=class_name,
            timestamp_s=float(timestamp_s),
            frame_index=int(frame_index),
            evidence_frame=evidence_frame,
            details=dict(details) if details is not None else {},
        )
        self._events.append(event)
        return event
