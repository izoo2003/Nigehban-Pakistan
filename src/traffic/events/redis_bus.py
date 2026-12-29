"""Event bus on Redis Streams. Works with Memurai, which speaks the same protocol."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import redis

from traffic.events.bus import (
    BusMessage,
    EventBus,
    EventBusError,
    GroupStart,
    UnknownGroupError,
    check_group_start,
    check_read_args,
    decode_event,
    encode_event,
)
from traffic.events.models import TrafficEvent

logger = logging.getLogger(__name__)

_FIELD = "event"
_NEW = ">"  # events never delivered to this group
_PENDING = "0"  # this consumer's unacknowledged events, from the oldest
_SOCKET_TIMEOUT_S = 5.0
# A single blocking call must end well before the socket timeout, or redis-py
# raises TimeoutError while the server is still waiting for an event.
_MAX_BLOCK_MS = 2000

_RawEntry = tuple[str, dict[str, str]]


@contextmanager
def _bus_errors() -> Iterator[None]:
    """Turn redis-py errors into `EventBusError`, so callers never see Redis types."""
    try:
        yield
    except redis.RedisError as exc:
        raise EventBusError(f"Redis: {exc}") from exc


class RedisStreamsEventBus(EventBus):
    """One Redis stream, read through Redis consumer groups."""

    def __init__(self, url: str, stream: str, max_length: int) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        self._stream = stream
        self._max_length = max_length
        self._client = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=_SOCKET_TIMEOUT_S,
            socket_connect_timeout=_SOCKET_TIMEOUT_S,
        )

    def ping(self) -> None:
        with _bus_errors():
            self._client.ping()

    def publish(self, event: TrafficEvent) -> str:
        payload = encode_event(event)
        with _bus_errors():
            return str(
                self._client.xadd(
                    self._stream,
                    {_FIELD: payload},
                    maxlen=self._max_length,
                    approximate=False,
                )
            )

    def create_group(self, group: str, *, start: GroupStart = "oldest") -> None:
        check_group_start(start)
        start_id = "$" if start == "latest" else "0"
        with _bus_errors():
            try:
                self._client.xgroup_create(
                    self._stream, group, id=start_id, mkstream=True
                )
            except redis.ResponseError as exc:
                if not str(exc).startswith("BUSYGROUP"):  # BUSYGROUP: already exists
                    raise

    def read(
        self, group: str, consumer: str, *, count: int, block_ms: int
    ) -> list[BusMessage]:
        check_read_args(count, block_ms)
        deadline = time.monotonic() + block_ms / 1000
        while True:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            # BLOCK 0 means "wait forever" in Redis, so leave the option out instead.
            block = min(remaining_ms, _MAX_BLOCK_MS) if remaining_ms > 0 else None
            entries = self._read_group(group, consumer, _NEW, count, block)
            if entries or block is None:
                return [_to_message(entry) for entry in entries]

    def read_pending(
        self, group: str, consumer: str, *, count: int
    ) -> list[BusMessage]:
        check_read_args(count)
        while True:
            entries = self._read_group(group, consumer, _PENDING, count, None)
            # Redis returns a pending ID with no fields once max_length removed it.
            dropped = [message_id for message_id, fields in entries if not fields]
            if dropped:
                logger.warning(
                    "%d pending event(s) for %s/%s were dropped by max_length",
                    len(dropped),
                    group,
                    consumer,
                )
                self.ack(group, dropped)
            kept = [_to_message(entry) for entry in entries if entry[1]]
            # Read again if this page held only dropped events: an empty result
            # must mean that nothing is pending.
            if kept or not dropped:
                return kept

    def ack(self, group: str, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        with _bus_errors():
            return int(self._client.xack(self._stream, group, *message_ids))

    def close(self) -> None:
        self._client.close()

    def _read_group(
        self, group: str, consumer: str, start: str, count: int, block: int | None
    ) -> list[_RawEntry]:
        with _bus_errors():
            try:
                reply = self._client.xreadgroup(
                    group, consumer, {self._stream: start}, count=count, block=block
                )
            except redis.ResponseError as exc:
                if str(exc).startswith("NOGROUP"):
                    raise UnknownGroupError(
                        f"Consumer group {group!r} does not exist"
                    ) from exc
                raise
        return [entry for _, entries in reply or [] for entry in entries]


def _to_message(entry: _RawEntry) -> BusMessage:
    message_id, fields = entry
    return BusMessage(message_id, decode_event(fields[_FIELD]))
