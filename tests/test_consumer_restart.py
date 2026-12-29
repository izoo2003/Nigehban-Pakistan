"""Kill the real consumer process again and again. Needs Redis."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest
import redis
import yaml

from traffic.events.models import TrafficEvent
from traffic.events.redis_bus import RedisStreamsEventBus

ROOT = Path(__file__).resolve().parents[1]
GROUP = "storage"
EVENTS = 2000
KILLS = 4
ROWS_BEFORE_KILL = 200  # new rows each process must store before it is killed
TIMEOUT_S = 60.0


def _write_config(tmp_path: Path, url: str, stream: str) -> Path:
    config = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text("utf-8"))
    config["event_bus"].update(backend="redis", redis_url=url, stream=stream)
    config["event_storage"].update(
        db_path=str(tmp_path / "events.db"),
        group=GROUP,
        batch_size=5,  # many small commits give a kill more places to land
        block_ms=200,
        retry_seconds=1,
    )
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@contextmanager
def _consumer_process(config_path: Path, url: str, log_path: Path) -> Iterator[subprocess.Popen]:
    """Run store_events.py, and kill it without warning when the block ends."""
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "store_events.py"), "--config", str(config_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "REDIS_URL": url},
        )
        try:
            yield process
        finally:
            process.kill()
            process.wait(timeout=10)


def _row_count(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    with closing(sqlite3.connect(db_path)) as connection:
        try:
            return int(connection.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        except sqlite3.OperationalError:  # the table is not there yet
            return 0


def _wait_until(done: Callable[[], bool], process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while not done():
        if process.poll() is not None or time.monotonic() > deadline:
            pytest.fail(f"Consumer stopped or timed out:\n{log_path.read_text('utf-8')}")
        time.sleep(0.005)


def test_killing_the_consumer_loses_and_duplicates_nothing(
    tmp_path: Path,
    redis_url: str,
    redis_stream: str,
    make_event: Callable[[int], TrafficEvent],
    stored_events: Callable[[Path], list[TrafficEvent]],
) -> None:
    config_path = _write_config(tmp_path, redis_url, redis_stream)
    db_path = tmp_path / "events.db"
    events = [make_event(number) for number in range(EVENTS)]
    bus = RedisStreamsEventBus(redis_url, redis_stream, EVENTS)
    try:
        for event in events:
            bus.publish(event)
    finally:
        bus.close()

    for kill in range(KILLS):
        target = _row_count(db_path) + ROWS_BEFORE_KILL
        log_path = tmp_path / f"consumer{kill}.log"
        with _consumer_process(config_path, redis_url, log_path) as process:
            _wait_until(
                lambda target=target: _row_count(db_path) >= target, process, log_path
            )
        assert _row_count(db_path) < EVENTS, "the kill came after all the work was done"

    with closing(redis.Redis.from_url(redis_url)) as client:

        def finished() -> bool:
            pending = client.xpending(redis_stream, GROUP)["pending"]
            return _row_count(db_path) >= EVENTS and pending == 0

        log_path = tmp_path / "consumer_last.log"
        with _consumer_process(config_path, redis_url, log_path) as process:
            _wait_until(finished, process, log_path)

    assert stored_events(db_path) == events
