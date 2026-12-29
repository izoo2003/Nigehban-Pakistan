"""Detect and track vehicles, write an annotated video and log track statistics."""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.ingest.video_reader import Frame, probe_video, read_frames
from traffic.tracking.draw import draw_tracks
from traffic.tracking.stats import TrackStats, TrackSummary
from traffic.tracking.tracker import VehicleTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROGRESS_EVERY = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument("--stride", type=int, help="Override video.stride for tuning")
    return parser.parse_args()


def open_writer(path: Path, fps: float, image: NDArray[np.uint8]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"OpenCV could not open a video writer for {path}")
    return writer


def stamp(image: NDArray[np.uint8], frame: Frame, tracked: int) -> None:
    text = f"t={frame.timestamp_s:6.1f}s  frame {frame.index}  tracked {tracked}"
    cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(
        image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
    )


def log_summary(summary: TrackSummary, short_track_seconds: float) -> None:
    logger.info(
        "Tracks: %d unique IDs, median lifetime %.1f s, %d shorter than %.1f s (%.0f%%)",
        summary.unique_ids,
        summary.median_duration_s,
        summary.short_tracks,
        short_track_seconds,
        100 * summary.short_tracks / summary.unique_ids if summary.unique_ids else 0.0,
    )
    for life in summary.longest:
        logger.info(
            "  #%d %s: %.1f s -> %.1f s (%.1f s, %d frames, classes %s)",
            life.track_id,
            life.main_class,
            life.first_s,
            life.last_s,
            life.duration_s,
            life.frames,
            dict(life.classes),
        )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    stride = args.stride or config.video.stride
    if stride < 1:
        raise ValueError(f"--stride must be >= 1, got {stride}")

    info = probe_video(config.video.path)
    processed_fps = info.fps / stride
    max_seconds = config.debug.tracking_max_seconds
    max_frames = None if max_seconds is None else math.ceil(max_seconds * processed_fps)
    output = config.debug.tracking_video
    output = output.with_name(f"{output.stem}_stride{stride}{output.suffix}")
    logger.info(
        "%s: %dx%d @ %.2f FPS, stride %d -> %.2f processed FPS, %s frames, writing %s",
        config.video.path,
        info.width,
        info.height,
        info.fps,
        stride,
        processed_fps,
        max_frames or "all",
        output,
    )

    d = config.detection
    detector = Detector(d.weights, d.classes, d.confidence, d.imgsz, d.device)
    tracker = VehicleTracker(config.tracking, processed_fps)
    stats = TrackStats()

    writer: cv2.VideoWriter | None = None
    detections_total = tracked_total = processed = 0
    started = time.perf_counter()
    try:
        for frame in read_frames(
            config.video.path, stride, config.video.resize_width, max_frames
        ):
            detections = apply_live_filters(
                detector.detect(frame.image), frame.image, d
            )
            tracks = tracker.update(detections, frame.timestamp_s)
            stats.update(tracks, frame.timestamp_s * config.video.time_scale)
            detections_total += len(detections)
            tracked_total += len(tracks)

            canvas = draw_tracks(frame.image, tracks)
            stamp(canvas, frame, len(tracks))
            if writer is None:
                writer = open_writer(output, processed_fps, canvas)
            writer.write(canvas)

            processed += 1
            if processed % PROGRESS_EVERY == 0:
                logger.info(
                    "%d frames, video t=%.1f s, %.1f FPS so far",
                    processed,
                    frame.timestamp_s,
                    processed / (time.perf_counter() - started),
                )
    finally:
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - started
    logger.info(
        "Processed %d frames in %.1f s (%.1f FPS incl. decode, draw and write) -> %s",
        processed,
        elapsed,
        processed / elapsed if elapsed else 0.0,
        output,
    )
    logger.info(
        "Detections %d, with a confirmed track ID %d (%.0f%%)",
        detections_total,
        tracked_total,
        100 * tracked_total / detections_total if detections_total else 0.0,
    )
    log_summary(stats.summary(config.tracking.short_track_seconds), config.tracking.short_track_seconds)


if __name__ == "__main__":
    main()
