"""Ping Kafka and TimescaleDB. This PC must not host either server."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.events.bus import EventBusError
from traffic.events.bus_factory import create_event_bus, resolve_kafka_bootstrap
from traffic.events.store_factory import create_event_store, resolve_timescale_url

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    config = load_config(parse_args().config)
    bootstrap = resolve_kafka_bootstrap(config.event_bus)
    url = resolve_timescale_url(config.event_storage)
    kafka_config = replace(
        config.event_bus, backend="kafka", kafka_bootstrap=bootstrap
    )
    storage = replace(
        config.event_storage, backend="timescale", timescale_url=url
    )
    bus = create_event_bus(kafka_config)
    try:
        bus.ping()
        logger.info("Kafka is reachable at %s", bootstrap)
    except EventBusError as exc:
        sys.exit(
            f"Kafka is not reachable ({exc}). "
            "This PC must not host Kafka. Run the 5.3 check on free Colab."
        )
    finally:
        bus.close()
    try:
        store = create_event_store(storage)
        store.close()
        logger.info("TimescaleDB is reachable")
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        sys.exit(
            f"TimescaleDB is not reachable ({exc}). "
            "This PC must not host TimescaleDB. Run the 5.3 check on free Colab."
        )


if __name__ == "__main__":
    main()
