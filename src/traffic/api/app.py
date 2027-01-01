"""Read-only FastAPI app over the event store, plus a live dashboard."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from traffic.api.counts import bucket_counts
from traffic.api.live import LiveEventHub, read_live_events
from traffic.config import PipelineConfig
from traffic.events.bus import EventBus
from traffic.events.bus_factory import create_event_bus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.store_factory import create_event_store
from traffic.events.store_protocol import EventStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(config: PipelineConfig, bus: EventBus | None = None) -> FastAPI:
    """Build the API. The database must already exist; this process never writes."""
    storage = config.event_storage
    if storage.backend == "sqlite" and not Path(storage.db_path).is_file():
        raise FileNotFoundError(
            f"Event database not found: {storage.db_path}. "
            "Run python scripts/store_events.py first."
        )
    with create_event_store(storage, readonly=True):
        pass

    api = config.api
    configured_camera = config.video.camera_id

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        hub = LiveEventHub()
        stop = asyncio.Event()
        owns_bus = bus is None
        live_bus = bus if bus is not None else create_event_bus(config.event_bus)
        app.state.hub = hub
        task = asyncio.create_task(
            read_live_events(
                live_bus,
                hub,
                group=api.dashboard_group,
                consumer=api.dashboard_consumer,
                batch_size=storage.batch_size,
                block_ms=api.live_block_ms,
                retry_seconds=storage.retry_seconds,
                stop=stop,
            )
        )
        try:
            yield
        finally:
            stop.set()
            timeout = api.live_block_ms / 1000 + 1
            try:
                await asyncio.wait_for(task, timeout=timeout)
            except TimeoutError:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if owns_bus:
                live_bus.close()

    app = FastAPI(title="Traffic event API", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def open_store() -> Iterator[EventStore]:
        store = create_event_store(storage, readonly=True)
        try:
            yield store
        finally:
            store.close()

    Store = Annotated[EventStore, Depends(open_store)]

    @app.get("/")
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/ui-config")
    def ui_config() -> dict[str, object]:
        return {
            "camera_id": configured_camera,
            "recent_event_limit": api.recent_event_limit,
            "default_bucket_seconds": api.default_bucket_seconds,
        }

    @app.get("/cameras")
    def cameras(store: Store) -> dict[str, list[str]]:
        seen = store.list_camera_ids()
        ordered = [configured_camera]
        for camera_id in seen:
            if camera_id not in ordered:
                ordered.append(camera_id)
        return {"cameras": ordered}

    @app.get("/events")
    def list_events(
        store: Store,
        camera_id: str | None = None,
        run_id: str | None = None,
        event_type: Annotated[EventType | None, Query(alias="type")] = None,
        limit: Annotated[int, Query(ge=1, le=api.max_limit)] = api.default_limit,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, object]:
        events = store.list_events(
            camera_id=camera_id,
            run_id=run_id,
            event_type=None if event_type is None else event_type.value,
            limit=limit,
            offset=offset,
        )
        return {
            "events": [event.to_dict() for event in events],
            "limit": limit,
            "offset": offset,
        }

    @app.get("/events/{event_id}")
    def get_event(event_id: str, store: Store) -> dict[str, object]:
        event = store.get_event(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return event.to_dict()

    @app.get("/counts")
    def counts(
        store: Store,
        camera_id: str | None = None,
        run_id: str | None = None,
        event_type: Annotated[EventType | None, Query(alias="type")] = None,
        bucket_seconds: Annotated[int, Query(ge=1)] = api.default_bucket_seconds,
        emitted_from: Annotated[datetime | None, Query(alias="from")] = None,
        emitted_to: Annotated[datetime | None, Query(alias="to")] = None,
    ) -> dict[str, object]:
        if (
            emitted_from is not None
            and emitted_to is not None
            and emitted_to < emitted_from
        ):
            raise HTTPException(status_code=422, detail="'to' must be >= 'from'")
        chosen = EventType.LINE_CROSSING if event_type is None else event_type
        events: list[TrafficEvent] = store.list_events(
            camera_id=camera_id,
            run_id=run_id,
            event_type=chosen.value,
            emitted_from=emitted_from,
            emitted_to=emitted_to,
            newest_first=False,
        )
        buckets = bucket_counts(
            events,
            bucket_seconds,
            start=emitted_from,
            end=emitted_to,
        )
        return {
            "bucket_seconds": bucket_seconds,
            "clock": "emitted_at",
            "type": chosen.value,
            "buckets": [bucket.to_dict() for bucket in buckets],
        }

    @app.websocket("/ws/events")
    async def live_events(websocket: WebSocket) -> None:
        hub: LiveEventHub = websocket.app.state.hub
        await hub.add(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await hub.remove(websocket)

    return app
