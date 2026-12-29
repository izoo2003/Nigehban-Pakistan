"""Detect vehicles on evenly spaced frames and save annotated copies."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.detection.detector import Detector
from traffic.detection.draw import draw_detections
from traffic.detection.filters import apply_live_filters
from traffic.ingest.video_reader import probe_video, read_frames

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    config = load_config(parse_args().config)
    samples = config.debug.sample_frames
    output_dir = config.debug.detections_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    info = probe_video(config.video.path)
    stride = max(1, info.frame_count // samples)
    logger.info(
        "Sampling %d frames from %d (every %d), resize_width=%s",
        samples,
        info.frame_count,
        stride,
        config.video.resize_width,
    )

    detection = config.detection
    detector = Detector(
        detection.weights,
        detection.classes,
        detection.confidence,
        detection.imgsz,
        detection.device,
    )

    totals: Counter[str] = Counter()
    for frame in read_frames(
        config.video.path, stride, config.video.resize_width, samples
    ):
        started = time.perf_counter()
        detections = apply_live_filters(
            detector.detect(frame.image), frame.image, detection
        )
        elapsed_ms = (time.perf_counter() - started) * 1000

        counts = Counter(d.class_name for d in detections)
        totals.update(counts)
        path = output_dir / f"frame_{frame.index:06d}.jpg"
        cv2.imwrite(str(path), draw_detections(frame.image, detections))
        logger.info(
            "Frame %6d (%7.2f s): %2d detections %s, inference %.0f ms -> %s",
            frame.index,
            frame.timestamp_s,
            len(detections),
            dict(counts),
            elapsed_ms,
            path,
        )

    logger.info("Totals across samples: %s", dict(totals))


if __name__ == "__main__":
    main()
