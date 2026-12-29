"""Publish pipeline events without letting a broken bus stop the video."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from traffic.events.bus import EventBus, EventBusError
from traffic.events.models import TrafficEvent

logger = logging.getLogger(__name__)


class EventPublisher:
    """Sends events to a bus and counts the ones it could not confirm.

    A failed call can block for seconds, so after one the bus is skipped for
    `retry_seconds`. Skipped events are not sent again later.
    """

    def __init__(
        self,
        bus: EventBus,
        retry_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bus = bus
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._retry_at: float | None = None  # set while the bus is failing
        self.published = 0
        self.unpublished = 0
        self.seconds_spent = 0.0

    def publish(self, event: TrafficEvent) -> bool:
        """Return True if the bus confirmed the event. Never raises `EventBusError`."""
        started = self._clock()
        if self._retry_at is not None and started < self._retry_at:
            self.unpublished += 1
            return False
        try:
            self._bus.publish(event)
        except EventBusError as exc:
            self.unpublished += 1
            self._retry_at = self._clock() + self._retry_seconds
            logger.warning(
                "Could not publish %s (%s). Next attempt in %.0f s or later.",
                event.event_id,
                exc,
                self._retry_seconds,
            )
            return False
        finally:
            self.seconds_spent += self._clock() - started
        if self._retry_at is not None:
            logger.info("Publishing works again; %d event(s) missed", self.unpublished)
            self._retry_at = None
        self.published += 1
        return True
