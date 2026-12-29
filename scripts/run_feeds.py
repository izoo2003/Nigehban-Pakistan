"""Simulate looped camera feeds and record CPU, RAM, FPS and lag."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import PipelineConfig, load_config
from traffic.detection.detector import Detector
from traffic.events.bus import EventBus, EventBusError
from traffic.events.bus_factory import create_event_bus
from traffic.ingest.video_reader import probe_video
from traffic.pipeline.multi_feed import (
    FeedRunResult,
    frame_size,
    run_feed_count,
    warmup_detector,
    write_report,
)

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
        "--feeds",
        default=None,
        type=int,
        help="Run this many feeds once. Default: start at feeds.start_count and raise.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.feeds is not None and args.feeds < 1:
        sys.exit("--feeds must be >= 1")
    bus = create_event_bus(config.event_bus)
    try:
        try:
            bus.ping()
        except EventBusError as exc:
            sys.exit(
                f"Event bus is not reachable: {exc}\n"
                "Start it with 'Start-Service Memurai', or set event_bus.backend: memory."
            )
        info = probe_video(config.video.path)
        width, height = frame_size(info.width, info.height, config.video.resize_width)
        detector = Detector(
            config.detection.weights,
            config.detection.classes,
            config.detection.confidence,
            config.detection.imgsz,
            config.detection.device,
        )
        warmup_detector(detector, width, height)
        results = _run(config, detector, bus, args.feeds)
        write_report(config.feeds.report_path, results)
        logger.info("Wrote %s", config.feeds.report_path)
        for result in results:
            logger.info(
                "feeds=%d fps=%.2f lag=%.3fs drops=%d cpu=%.1f%% ram=%.0fMB events=%d cameras=%s %s",
                result.feed_count,
                result.fps,
                result.mean_lag_s,
                result.drops,
                result.cpu_percent,
                result.ram_mb,
                result.events,
                ",".join(result.camera_ids),
                ("SATURATED: " + "; ".join(result.reasons)) if result.reasons else "ok",
            )
    finally:
        bus.close()


def _run(
    config: PipelineConfig,
    detector: Detector,
    bus: EventBus,
    chosen: int | None,
) -> list[FeedRunResult]:
    if chosen is not None:
        return [run_feed_count(config, detector, bus, chosen)]
    results: list[FeedRunResult] = []
    for count in range(config.feeds.start_count, config.feeds.max_count + 1):
        result = run_feed_count(config, detector, bus, count)
        results.append(result)
        if result.reasons:
            logger.info("Stopping at %d feed(s): %s", count, "; ".join(result.reasons))
            break
    else:
        logger.info(
            "Reached feeds.max_count=%d without crossing a saturation limit",
            config.feeds.max_count,
        )
    return results


if __name__ == "__main__":
    main()
