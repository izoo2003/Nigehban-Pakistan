"""Build the event bus chosen in the config."""

from __future__ import annotations

import os

from traffic.config import EventBusConfig
from traffic.events.bus import EventBus
from traffic.events.memory_bus import InMemoryEventBus

REDIS_URL_ENV = "REDIS_URL"


def resolve_redis_url(config: EventBusConfig) -> str:
    """Prefer the REDIS_URL environment variable, so passwords stay out of YAML."""
    return os.environ.get(REDIS_URL_ENV) or config.redis_url


def create_event_bus(config: EventBusConfig) -> EventBus:
    if config.backend == "memory":
        return InMemoryEventBus(config.max_length)
    if config.backend == "redis":
        # Imported here so the memory backend works without the redis package.
        from traffic.events.redis_bus import RedisStreamsEventBus

        return RedisStreamsEventBus(
            resolve_redis_url(config), config.stream, config.max_length
        )
    raise ValueError(f"Unknown event bus backend: {config.backend!r}")
