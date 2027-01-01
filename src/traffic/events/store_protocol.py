"""Storage interface shared by SQLite and TimescaleDB."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from traffic.events.models import TrafficEvent


@runtime_checkable
class EventStore(Protocol):
    """Idempotent event storage. Adding the same event again is harmless."""

    def add(self, events: Sequence[TrafficEvent]) -> int:
        """Save all events or none, and return how many were not stored before."""

    def list_camera_ids(self) -> list[str]:
        """Return distinct camera IDs already stored, in name order."""

    def get_event(self, event_id: str) -> TrafficEvent | None:
        """Return one event, or `None` if it is not stored."""

    def list_events(
        self,
        *,
        camera_id: str | None = None,
        run_id: str | None = None,
        event_type: str | None = None,
        emitted_from: datetime | None = None,
        emitted_to: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[TrafficEvent]:
        """Return matching events. Newest first unless `newest_first` is false."""

    def close(self) -> None:
        """Release the connection held by the store."""

    def __enter__(self) -> Self:
        """Return this store."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the store."""
