"""Event bus interface shared by the in-memory and Redis Streams versions.

Delivery is at-least-once: a message stays pending until it is acknowledged, so a
consumer that crashes before `ack` receives it again. Consumers must be idempotent.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from traffic.events.models import TrafficEvent

GroupStart = Literal["oldest", "latest"]


class EventBusError(RuntimeError):
    """Raised when the bus cannot be reached or refuses a request."""


class UnknownGroupError(LookupError):
    """Raised when reading from a consumer group that was never created."""


@dataclass(frozen=True)
class BusMessage:
    """One delivered event. `message_id` is opaque: pass it back to `ack`."""

    message_id: str
    event: TrafficEvent


class EventBus(ABC):
    """An ordered, bounded log of events read through consumer groups.

    Every method raises `EventBusError` if the server fails, whatever the backend.
    """

    @abstractmethod
    def ping(self) -> None:
        """Raise `EventBusError` if the bus cannot be reached."""

    @abstractmethod
    def publish(self, event: TrafficEvent) -> str:
        """Append an event and return its message ID.

        After an `EventBusError` the event may still have been stored, for example
        when only the reply was lost.
        """

    @abstractmethod
    def create_group(self, group: str, *, start: GroupStart = "oldest") -> None:
        """Create a group. Safe to repeat: an existing group keeps its position.

        `oldest` delivers events already on the bus. `latest` delivers only events
        published after the group is created.
        """

    @abstractmethod
    def read(
        self, group: str, consumer: str, *, count: int, block_ms: int
    ) -> list[BusMessage]:
        """Return up to `count` events new to this group.

        Waits up to `block_ms` for the first one; 0 returns immediately.
        """

    @abstractmethod
    def read_pending(
        self, group: str, consumer: str, *, count: int
    ) -> list[BusMessage]:
        """Return up to `count` events this consumer read but has not acknowledged."""

    @abstractmethod
    def ack(self, group: str, message_ids: Sequence[str]) -> int:
        """Mark messages as processed and return how many were still pending."""

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the bus."""


def encode_event(event: TrafficEvent) -> str:
    return json.dumps(event.to_dict(), sort_keys=True)


def decode_event(payload: str) -> TrafficEvent:
    return TrafficEvent.from_dict(json.loads(payload))


def check_read_args(count: int, block_ms: int = 0) -> None:
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if block_ms < 0:
        raise ValueError(f"block_ms must be >= 0, got {block_ms}")


def check_group_start(start: str) -> None:
    if start not in ("oldest", "latest"):
        raise ValueError(f"start must be 'oldest' or 'latest', got {start!r}")
