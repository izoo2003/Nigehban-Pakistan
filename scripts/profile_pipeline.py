"""Time decode, inference, tracking, events and storage on one clip."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import PipelineConfig, load_config
from traffic.events.bus import EventBusError
from traffic.events.bus_factory import create_event_bus, resolve_redis_url
from traffic.pipeline.profile import profile_bus_config, run_profile, write_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument(
        "--seconds",
        default=None,
        type=float,
        help="Override profile.seconds for a shorter or longer run.",
    )
    return parser.parse_args()


def delete_profile_stream(config: PipelineConfig) -> None:
    """Remove the isolated profile stream so demo Redis stays clean."""
    if config.event_bus.backend != "redis":
        return
    import redis

    client = redis.Redis.from_url(resolve_redis_url(config.event_bus))
    try:
        client.delete(config.profile.stream)
    finally:
        client.close()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.seconds is not None:
        if args.seconds <= 0:
            raise ValueError(f"--seconds must be > 0, got {args.seconds!r}")
        config = replace(config, profile=replace(config.profile, seconds=args.seconds))

    bus_config = profile_bus_config(config)
    bus = create_event_bus(bus_config.event_bus)
    try:
        try:
            bus.ping()
        except EventBusError as exc:
            sys.exit(
                f"Event bus is not reachable: {exc}\n"
                "Start it with 'Start-Service Memurai', or set event_bus.backend: memory."
            )
        delete_profile_stream(config)
        bus.create_group(config.profile.group)
        result = run_profile(config, bus)
        write_report(config.profile.report_path, result)
        logger.info("Wrote %s", config.profile.report_path)
        logger.info(
            "Bottleneck among decode/inference/tracking/events/storage: %s",
            result.required_bottleneck,
        )
    finally:
        bus.close()
        delete_profile_stream(config)


if __name__ == "__main__":
    main()
