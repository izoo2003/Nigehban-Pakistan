"""Build the event store chosen in the config."""

from __future__ import annotations

import os

from traffic.config import EventStorageConfig
from traffic.events.store import SqliteEventStore
from traffic.events.store_protocol import EventStore

TIMESCALE_URL_ENV = "TIMESCALE_URL"


def resolve_timescale_url(config: EventStorageConfig) -> str:
    """Prefer TIMESCALE_URL, so passwords stay out of YAML."""
    return os.environ.get(TIMESCALE_URL_ENV) or config.timescale_url


def create_event_store(
    config: EventStorageConfig, *, readonly: bool = False
) -> EventStore:
    if config.backend == "sqlite":
        return SqliteEventStore(config.db_path, readonly=readonly)
    if config.backend == "timescale":
        from traffic.events.timescale_store import TimescaleEventStore

        return TimescaleEventStore(resolve_timescale_url(config), readonly=readonly)
    raise ValueError(f"Unknown event store backend: {config.backend!r}")
