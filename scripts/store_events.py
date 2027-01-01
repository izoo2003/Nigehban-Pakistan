"""Save events from the bus to SQLite until Ctrl+C. Safe to kill and restart."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import PipelineConfig, load_config
from traffic.events.bus_factory import create_event_bus
from traffic.events.consumer import EventConsumer
from traffic.events.store_factory import create_event_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def consume(config: PipelineConfig) -> None:
    storage = config.event_storage
    bus = create_event_bus(config.event_bus)
    try:
        with create_event_store(storage) as store:
            consumer = EventConsumer(
                bus,
                store,
                group=storage.group,
                consumer=storage.consumer,
                batch_size=storage.batch_size,
                block_ms=storage.block_ms,
                retry_seconds=storage.retry_seconds,
            )
            target = (
                storage.db_path
                if storage.backend == "sqlite"
                else "TimescaleDB"
            )
            logger.info("Saving events to %s. Press Ctrl+C to stop.", target)
            try:
                consumer.run()
            finally:
                logger.info(
                    "This session: %d event(s) stored, %d duplicate(s) ignored",
                    consumer.stored,
                    consumer.duplicates,
                )
    finally:
        bus.close()


def main() -> None:
    config = load_config(parse_args().config)
    if config.event_bus.backend == "memory":
        sys.exit(
            "The memory bus is private to one process; "
            "set event_bus.backend to redis or kafka"
        )
    try:
        consume(config)
    except KeyboardInterrupt:
        logger.info("Stopped")
    except sqlite3.Error as exc:
        sys.exit(f"Could not save events: {exc}")


if __name__ == "__main__":
    main()
