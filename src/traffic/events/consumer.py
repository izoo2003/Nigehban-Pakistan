"""Move events from the bus into storage without losing or repeating any."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence

from traffic.events.bus import BusMessage, EventBus, EventBusError, UnknownGroupError
from traffic.events.store import SqliteEventStore

logger = logging.getLogger(__name__)


def _never() -> bool:
    return False


class EventConsumer:
    """Reads events, commits them to the store, and only then acknowledges them.

    A crash before the commit leaves the events pending, so they are read again. A
    crash after it delivers them twice, and the store ignores the second copy.
    """

    def __init__(
        self,
        bus: EventBus,
        store: SqliteEventStore,
        *,
        group: str,
        consumer: str,
        batch_size: int,
        block_ms: int,
        retry_seconds: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._bus = bus
        self._store = store
        self._group = group
        self._consumer = consumer
        self._batch_size = batch_size
        self._block_ms = block_ms
        self._retry_seconds = retry_seconds
        self._sleep = sleep
        self.stored = 0
        self.duplicates = 0

    def run(self, should_stop: Callable[[], bool] = _never) -> None:
        """Consume until `should_stop` returns True. Storage errors are not caught."""
        while not should_stop():
            try:
                self.recover()
                while not should_stop():
                    self.read_new()
            except (EventBusError, UnknownGroupError) as exc:
                # Start over from recover(): Redis may have delivered events in a
                # reply that never arrived, and those are now pending.
                logger.warning(
                    "Event bus problem (%s). Trying again in %.0f s.",
                    exc,
                    self._retry_seconds,
                )
                self._sleep(self._retry_seconds)

    def recover(self) -> None:
        """Create the group if needed, then finish events left over from before."""
        self._bus.create_group(self._group)
        while messages := self._bus.read_pending(
            self._group, self._consumer, count=self._batch_size
        ):
            logger.info("Finishing %d pending event(s)", len(messages))
            self._save(messages)

    def read_new(self) -> None:
        """Wait for new events and save one batch of them."""
        messages = self._bus.read(
            self._group, self._consumer, count=self._batch_size, block_ms=self._block_ms
        )
        if messages:
            self._save(messages)

    def _save(self, messages: Sequence[BusMessage]) -> None:
        new = self._store.add([message.event for message in messages])
        # Counted before the ack, because the events are stored even if it fails.
        self.stored += new
        self.duplicates += len(messages) - new
        self._bus.ack(self._group, [message.message_id for message in messages])
        logger.info("Stored %d event(s), %d already stored", new, len(messages) - new)
