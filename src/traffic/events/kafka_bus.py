"""Event bus on Apache Kafka. One partition keeps the Redis Streams order."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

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

_PARTITION = 0
_TIMEOUT_S = 5.0
_TOPIC_OK = re.compile(r"[^A-Za-z0-9._-]")


def topic_name(stream: str) -> str:
    """Map a Redis-style stream name onto a Kafka topic name."""
    cleaned = _TOPIC_OK.sub(".", stream).strip(".")
    if not cleaned:
        raise ValueError(f"stream name cannot become a Kafka topic: {stream!r}")
    return cleaned[:249]


@dataclass
class _Group:
    start: GroupStart
    next_offset: int
    pending: dict[int, str] = field(default_factory=dict)  # offset -> consumer
    events: dict[int, TrafficEvent] = field(default_factory=dict)


class KafkaEventBus(EventBus):
    """One Kafka topic, read through consumer groups with Redis-style pending acks."""

    def __init__(self, bootstrap: str, stream: str, max_length: int) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        self._bootstrap = bootstrap
        self._topic = topic_name(stream)
        self._max_length = max_length
        self._lock = threading.RLock()
        self._groups: dict[str, _Group] = {}
        self._producer = None
        self._admin = None
        self._consumer = None

    def ping(self) -> None:
        with self._lock:
            self._ensure_clients()
            try:
                self._admin.list_topics(timeout=_TIMEOUT_S)
            except Exception as exc:
                raise EventBusError(f"Kafka: {exc}") from exc

    def publish(self, event: TrafficEvent) -> str:
        payload = encode_event(event)
        with self._lock:
            self._ensure_topic()
            delivered: dict[str, object] = {}

            def _done(error: object, message: object) -> None:
                if error is not None:
                    delivered["error"] = error
                else:
                    delivered["offset"] = message.offset()  # type: ignore[union-attr]

            try:
                self._producer.produce(
                    self._topic,
                    value=payload.encode("utf-8"),
                    partition=_PARTITION,
                    callback=_done,
                )
                remaining = self._producer.flush(_TIMEOUT_S)
            except Exception as exc:
                raise EventBusError(f"Kafka: {exc}") from exc
            if remaining or "error" in delivered or "offset" not in delivered:
                raise EventBusError(
                    f"Kafka: publish failed ({delivered.get('error', 'timeout')})"
                )
            offset = int(delivered["offset"])
            self._trim()
            return str(offset)

    def create_group(self, group: str, *, start: GroupStart = "oldest") -> None:
        check_group_start(start)
        with self._lock:
            self._ensure_topic()
            if group in self._groups:
                return
            low, high = self._watermarks()
            next_offset = high if start == "latest" else low
            self._groups[group] = _Group(start=start, next_offset=next_offset)

    def read(
        self, group: str, consumer: str, *, count: int, block_ms: int
    ) -> list[BusMessage]:
        check_read_args(count, block_ms)
        deadline = time.monotonic() + block_ms / 1000
        while True:
            with self._lock:
                state = self._group(group)
                # Pending stays until read_pending, matching Redis and memory.
                self._skip_trimmed(state)
                messages = self._take_new(state, consumer, count)
                if messages or block_ms == 0 or time.monotonic() >= deadline:
                    return messages
            time.sleep(0.05)

    def read_pending(
        self, group: str, consumer: str, *, count: int
    ) -> list[BusMessage]:
        check_read_args(count)
        with self._lock:
            state = self._group(group)
            dropped = self._drop_trimmed(group, state, consumer=consumer)
            if dropped:
                logger.warning(
                    "%d pending event(s) for %s/%s were dropped by max_length",
                    dropped,
                    group,
                    consumer,
                )
            low, _high = self._watermarks()
            mine = sorted(
                offset
                for offset, owner in state.pending.items()
                if owner == consumer
            )
            kept: list[BusMessage] = []
            for offset in mine:
                if offset < low:
                    continue
                event = state.events.get(offset) or self._read_offset(offset)
                if event is None:
                    continue
                state.events[offset] = event
                kept.append(BusMessage(str(offset), event))
                if len(kept) >= count:
                    break
            return kept

    def ack(self, group: str, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        with self._lock:
            state = self._groups.get(group)
            if state is None:
                return 0
            removed = 0
            for message_id in message_ids:
                offset = int(message_id)
                if offset in state.pending:
                    del state.pending[offset]
                    state.events.pop(offset, None)
                    removed += 1
            return removed

    def close(self) -> None:
        with self._lock:
            if self._consumer is not None:
                self._consumer.close()
                self._consumer = None
            if self._producer is not None:
                self._producer.flush(_TIMEOUT_S)
                self._producer = None
            self._admin = None

    def _group(self, group: str) -> _Group:
        try:
            return self._groups[group]
        except KeyError:
            raise UnknownGroupError(
                f"Consumer group {group!r} does not exist"
            ) from None

    def _ensure_clients(self) -> None:
        if self._producer is not None:
            return
        try:
            from confluent_kafka import Consumer, Producer
            from confluent_kafka.admin import AdminClient
        except ImportError as exc:
            raise EventBusError("Kafka: confluent-kafka is not installed") from exc
        common = {"bootstrap.servers": self._bootstrap}
        self._admin = AdminClient(common)
        self._producer = Producer({**common, "acks": "all"})
        self._consumer = Consumer(
            {
                **common,
                "group.id": f"traffic-reader-{self._topic}",
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
            }
        )

    def _ensure_topic(self) -> None:
        self._ensure_clients()
        from confluent_kafka import KafkaException
        from confluent_kafka.admin import NewTopic

        try:
            metadata = self._admin.list_topics(timeout=_TIMEOUT_S)
        except Exception as exc:
            raise EventBusError(f"Kafka: {exc}") from exc
        if self._topic in metadata.topics and metadata.topics[self._topic].error is None:
            return
        futures = self._admin.create_topics(
            [NewTopic(self._topic, num_partitions=1, replication_factor=1)]
        )
        try:
            futures[self._topic].result(_TIMEOUT_S)
        except KafkaException as exc:
            if "TOPIC_ALREADY_EXISTS" not in str(exc):
                raise EventBusError(f"Kafka: {exc}") from exc
        except Exception as exc:
            raise EventBusError(f"Kafka: {exc}") from exc

    def _watermarks(self) -> tuple[int, int]:
        from confluent_kafka import TopicPartition

        self._ensure_topic()
        try:
            low, high = self._consumer.get_watermark_offsets(
                TopicPartition(self._topic, _PARTITION), timeout=_TIMEOUT_S
            )
        except Exception as exc:
            raise EventBusError(f"Kafka: {exc}") from exc
        return int(low), int(high)

    def _trim(self) -> None:
        low, high = self._watermarks()
        kept = high - low
        if kept <= self._max_length:
            return
        cutoff = high - self._max_length
        from confluent_kafka import TopicPartition

        futures = self._admin.delete_records(
            [TopicPartition(self._topic, _PARTITION, cutoff)]
        )
        try:
            # confluent-kafka keys this dict by TopicPartition; the offset on
            # the key is not always the cutoff we sent.
            next(iter(futures.values())).result(_TIMEOUT_S)
        except Exception as exc:
            raise EventBusError(f"Kafka: {exc}") from exc
        for state in self._groups.values():
            state.next_offset = max(state.next_offset, cutoff)

    def _skip_trimmed(self, state: _Group) -> int:
        """Move the unread cursor past records that max_length already deleted."""
        low, _high = self._watermarks()
        state.next_offset = max(state.next_offset, low)
        return low

    def _drop_trimmed(
        self, group: str, state: _Group, *, consumer: str | None = None
    ) -> int:
        low = self._skip_trimmed(state)
        dropped = [
            offset
            for offset, owner in state.pending.items()
            if offset < low and (consumer is None or owner == consumer)
        ]
        for offset in dropped:
            del state.pending[offset]
            state.events.pop(offset, None)
        return len(dropped)

    def _take_new(
        self, state: _Group, consumer: str, count: int
    ) -> list[BusMessage]:
        _low, high = self._watermarks()
        messages: list[BusMessage] = []
        while len(messages) < count and state.next_offset < high:
            offset = state.next_offset
            event = self._read_offset(offset)
            state.next_offset += 1
            if event is None:
                continue
            state.pending[offset] = consumer
            state.events[offset] = event
            messages.append(BusMessage(str(offset), event))
        return messages

    def _read_offset(self, offset: int) -> TrafficEvent | None:
        from confluent_kafka import TopicPartition

        deadline = time.monotonic() + _TIMEOUT_S
        message = None
        try:
            self._consumer.assign(
                [TopicPartition(self._topic, _PARTITION, offset)]
            )
            while message is None and time.monotonic() < deadline:
                message = self._consumer.poll(0.2)
        except Exception as exc:
            raise EventBusError(f"Kafka: {exc}") from exc
        if message is None:
            return None
        if message.error():
            # OFFSET_OUT_OF_RANGE means max_length already deleted this record.
            return None
        value = message.value()
        if value is None:
            return None
        return decode_event(value.decode("utf-8"))
