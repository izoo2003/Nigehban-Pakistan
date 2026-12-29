"""In-process event bus for tests and single-process runs. Nothing is saved to disk."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

from traffic.events.bus import (
    BusMessage,
    EventBus,
    GroupStart,
    UnknownGroupError,
    check_group_start,
    check_read_args,
    decode_event,
    encode_event,
)
from traffic.events.models import TrafficEvent

logger = logging.getLogger(__name__)


@dataclass
class _Group:
    last_delivered: int = 0
    pending: dict[int, str] = field(default_factory=dict)  # message ID -> consumer


class InMemoryEventBus(EventBus):
    """Thread-safe bus with the same delivery rules as the Redis version."""

    def __init__(self, max_length: int) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        self._max_length = max_length
        # Events are kept as JSON so both buses reject and round-trip the same data.
        self._entries: dict[int, str] = {}
        self._last_id = 0
        self._groups: dict[str, _Group] = {}
        self._changed = threading.Condition()

    def ping(self) -> None:
        """Always reachable: the bus lives in this process."""

    def publish(self, event: TrafficEvent) -> str:
        payload = encode_event(event)
        with self._changed:
            self._last_id += 1
            self._entries[self._last_id] = payload
            if len(self._entries) > self._max_length:
                del self._entries[next(iter(self._entries))]
            self._changed.notify_all()
            return str(self._last_id)

    def create_group(self, group: str, *, start: GroupStart = "oldest") -> None:
        check_group_start(start)
        with self._changed:
            if group in self._groups:
                return
            last_delivered = self._last_id if start == "latest" else 0
            self._groups[group] = _Group(last_delivered=last_delivered)

    def read(
        self, group: str, consumer: str, *, count: int, block_ms: int
    ) -> list[BusMessage]:
        check_read_args(count, block_ms)
        with self._changed:
            state = self._group(group)
            self._changed.wait_for(
                lambda: self._last_id > state.last_delivered, timeout=block_ms / 1000
            )
            new_ids = [i for i in self._entries if i > state.last_delivered][:count]
            for message_id in new_ids:
                state.pending[message_id] = consumer
                state.last_delivered = message_id
            return [self._message(message_id) for message_id in new_ids]

    def read_pending(
        self, group: str, consumer: str, *, count: int
    ) -> list[BusMessage]:
        check_read_args(count)
        with self._changed:
            state = self._group(group)
            mine = sorted(i for i, owner in state.pending.items() if owner == consumer)
            dropped = [i for i in mine if i not in self._entries]
            if dropped:
                logger.warning(
                    "%d pending event(s) for %s/%s were dropped by max_length",
                    len(dropped),
                    group,
                    consumer,
                )
                for message_id in dropped:
                    del state.pending[message_id]
            kept = [i for i in mine if i in self._entries]
            return [self._message(message_id) for message_id in kept[:count]]

    def ack(self, group: str, message_ids: Sequence[str]) -> int:
        with self._changed:
            state = self._groups.get(group)
            if state is None:
                return 0
            removed = [state.pending.pop(int(i), None) for i in message_ids]
            return sum(owner is not None for owner in removed)

    def close(self) -> None:
        """Nothing to release."""

    def _group(self, group: str) -> _Group:
        try:
            return self._groups[group]
        except KeyError:
            raise UnknownGroupError(f"Consumer group {group!r} does not exist") from None

    def _message(self, message_id: int) -> BusMessage:
        return BusMessage(str(message_id), decode_event(self._entries[message_id]))
