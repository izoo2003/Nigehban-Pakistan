"""Print events from the bus as they arrive. A debug tool: it stores nothing."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.events.bus import EventBus, EventBusError
from traffic.events.bus_factory import create_event_bus
from traffic.events.models import TrafficEvent

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s.%(msecs)03d %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

GROUP = "watch"
CONSUMER = "terminal"
READ_COUNT = 50
BLOCK_MS = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def describe(event: TrafficEvent) -> str:
    delay_ms = (datetime.now(UTC) - event.emitted_at).total_seconds() * 1000
    return (
        f"delay {delay_ms:.0f} ms  video t={event.timestamp_s:.2f} s  "
        f"{event.class_name}  {event.event_id}  {event.details}"
    )


def watch(bus: EventBus) -> None:
    bus.create_group(GROUP)
    logger.info("Watching for events. Press Ctrl+C to stop.")
    while True:
        messages = bus.read(GROUP, CONSUMER, count=READ_COUNT, block_ms=BLOCK_MS)
        for message in messages:
            logger.info(describe(message.event))
        bus.ack(GROUP, [message.message_id for message in messages])


def main() -> None:
    config = load_config(parse_args().config).event_bus
    if config.backend == "memory":
        sys.exit("The memory bus is private to one process; set event_bus.backend: redis")
    bus = create_event_bus(config)
    try:
        watch(bus)
    except KeyboardInterrupt:
        logger.info("Stopped")
    except EventBusError as exc:
        sys.exit(f"Event bus failed: {exc}")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
