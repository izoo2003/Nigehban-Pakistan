"""Read live events from the bus and fan them out to dashboard browsers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

from traffic.events.bus import EventBus, EventBusError, UnknownGroupError
from traffic.events.models import TrafficEvent

logger = logging.getLogger(__name__)


class LiveEventHub:
    """Holds dashboard WebSocket clients and the current live-feed status."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self.live = False

    async def add(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients.add(websocket)
        await websocket.send_json({"kind": "status", "live": self.live})

    async def remove(self, websocket: WebSocket) -> None:
        self._clients.discard(websocket)

    async def set_live(self, live: bool) -> None:
        if self.live == live:
            return
        self.live = live
        await self._broadcast({"kind": "status", "live": live})

    async def publish(self, event: TrafficEvent) -> None:
        await self._broadcast({"kind": "event", "event": event.to_dict()})

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_json(payload)
            except (WebSocketDisconnect, RuntimeError):
                stale.append(client)
        for client in stale:
            self._clients.discard(client)


async def read_live_events(
    bus: EventBus,
    hub: LiveEventHub,
    *,
    group: str,
    consumer: str,
    batch_size: int,
    block_ms: int,
    retry_seconds: float,
    stop: asyncio.Event,
) -> None:
    """Follow the dashboard consumer group until `stop` is set.

    Redis reads run in a worker thread so a blocking wait cannot stall the API.
    """
    ready = False
    while not stop.is_set():
        try:
            if not ready:
                await asyncio.to_thread(bus.ping)
                await asyncio.to_thread(bus.create_group, group, start="latest")
                ready = True
                await hub.set_live(True)
                logger.info("Dashboard live feed is reading group %s", group)
            pending = await asyncio.to_thread(
                bus.read_pending, group, consumer, count=batch_size
            )
            messages = pending or await asyncio.to_thread(
                bus.read, group, consumer, count=batch_size, block_ms=block_ms
            )
            if not messages:
                continue
            for message in messages:
                await hub.publish(message.event)
            await asyncio.to_thread(
                bus.ack, group, [message.message_id for message in messages]
            )
        except (EventBusError, UnknownGroupError) as exc:
            ready = False
            await hub.set_live(False)
            logger.warning(
                "Dashboard live feed problem (%s). Trying again in %.0f s.",
                exc,
                retry_seconds,
            )
            try:
                await asyncio.wait_for(stop.wait(), timeout=retry_seconds)
            except TimeoutError:
                pass
