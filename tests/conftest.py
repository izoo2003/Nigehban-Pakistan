"""Fixtures shared by the event bus, storage and consumer tests."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import redis

from traffic.config import load_config
from traffic.events.bus_factory import resolve_kafka_bootstrap, resolve_redis_url
from traffic.events.kafka_bus import topic_name
from traffic.events.models import EventType, TrafficEvent
from traffic.events.store_factory import resolve_timescale_url

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"


@pytest.fixture(scope="session")
def redis_url() -> str:
    url = resolve_redis_url(load_config(CONFIG_PATH).event_bus)
    client = redis.Redis.from_url(url, socket_connect_timeout=2)
    try:
        client.ping()
    except (redis.ConnectionError, redis.TimeoutError):
        pytest.skip("Redis is not running; start it with: Start-Service Memurai")
    finally:
        client.close()
    return url


@pytest.fixture
def redis_stream(redis_url: str) -> Iterator[str]:
    """A stream name used by one test only, deleted afterwards."""
    stream = f"test:traffic:{uuid.uuid4().hex}"
    yield stream
    client = redis.Redis.from_url(redis_url)
    client.delete(stream)
    client.close()


@pytest.fixture(scope="session")
def kafka_bootstrap() -> str:
    bootstrap = resolve_kafka_bootstrap(load_config(CONFIG_PATH).event_bus)
    try:
        from confluent_kafka.admin import AdminClient
    except ImportError:
        pytest.skip("confluent-kafka is not installed")
    admin = AdminClient({"bootstrap.servers": bootstrap})
    try:
        admin.list_topics(timeout=3)
    except Exception as exc:  # noqa: BLE001  # broker errors vary by client version
        pytest.skip(
            "Kafka is not running; this PC must not host Kafka. Use free Colab. "
            f"({exc})"
        )
    return bootstrap


@pytest.fixture
def kafka_stream(kafka_bootstrap: str) -> Iterator[str]:
    """A topic name used by one test only, deleted afterwards."""
    stream = f"test:traffic:{uuid.uuid4().hex}"
    yield stream
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": kafka_bootstrap})
    admin.delete_topics([topic_name(stream)])


@pytest.fixture(scope="session")
def timescale_url() -> str:
    url = resolve_timescale_url(load_config(CONFIG_PATH).event_storage)
    try:
        import psycopg
    except ImportError:
        pytest.skip("psycopg is not installed")
    try:
        with psycopg.connect(url, connect_timeout=3) as connection:
            connection.execute("SELECT 1")
    except psycopg.Error:
        pytest.skip(
            "TimescaleDB is not running; this PC must not host it. Use free Colab."
        )
    return url


@pytest.fixture
def make_event() -> Callable[[int], TrafficEvent]:
    """Build a distinct event for each number."""

    def build(number: int) -> TrafficEvent:
        return TrafficEvent(
            event_id=f"cam1:run1:line_crossing:{number}:leftward",
            camera_id="cam1",
            run_id="run1",
            emitted_at=datetime(2026, 12, 29, 10, 0, tzinfo=UTC)
            + timedelta(milliseconds=number),
            event_type=EventType.LINE_CROSSING,
            track_id=number,
            class_name="rickshaw",
            timestamp_s=1.5 * number,
            frame_index=45 * number,
            details={"direction": "leftward", "speed_kmh": 21.4},
        )

    return build


@pytest.fixture
def stored_events() -> Callable[[Path], list[TrafficEvent]]:
    """Read every stored row back as an event, in insertion order."""

    def read(db_path: Path) -> list[TrafficEvent]:
        with closing(sqlite3.connect(db_path)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute("SELECT * FROM events ORDER BY rowid").fetchall()
        return [
            TrafficEvent.from_dict(
                {**dict(row), "type": row["event_type"], "details": json.loads(row["details"])}
            )
            for row in rows
        ]

    return read
