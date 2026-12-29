"""Detect, track, and count vehicles that cross a configured line."""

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

from traffic.analytics.counter import Crossing, LineCounter
from traffic.analytics.draw import draw_counting
from traffic.analytics.line import to_pixels
from traffic.config import CountingConfig, load_config
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.ingest.video_reader import Frame, VideoInfo, probe_video, read_frames
from traffic.tracking.draw import draw_tracks
from traffic.tracking.tracker import VehicleTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROGRESS_EVERY = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def frame_size(info: VideoInfo, resize_width: int | None) -> tuple[int, int]:
    """Match `read_frames`: width is the resize target, height keeps the aspect."""
    if resize_width is None or resize_width == info.width:
        return info.width, info.height
    return resize_width, max(1, round(info.height * resize_width / info.width))


def open_writer(path: Path, fps: float, image: NDArray[np.uint8]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"OpenCV could not open a video writer for {path}")
    return writer


def stamp(image: NDArray[np.uint8], frame: Frame) -> None:
    text = f"t={frame.timestamp_s:6.1f}s  frame {frame.index}"
    origin = (10, image.shape[0] - 12)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def log_crossing(crossing: Crossing) -> None:
    logger.info(
        "Crossing t=%5.2f s  #%d  %s  %s",
        crossing.timestamp_s,
        crossing.track_id,
        crossing.class_name,
        crossing.direction,
    )


def log_totals(counter: LineCounter, counting: CountingConfig) -> None:
    totals = counter.totals()
    for direction in (counting.positive_direction, counting.negative_direction):
        parts = [
            f"{class_name} {count}"
            for (class_name, counted_direction), count in sorted(totals.items())
            if counted_direction == direction
        ]
        logger.info("%s: %s", direction, ", ".join(parts) if parts else "0")
    logger.info("Crossings: %d", len(counter.crossings))


def main() -> None:
    config = load_config(parse_args().config)
    counting = config.counting
    info = probe_video(config.video.path)
    stride = config.video.stride
    processed_fps = info.fps / stride
    width, height = frame_size(info, config.video.resize_width)
    start = to_pixels(counting.line.start, width, height)
    end = to_pixels(counting.line.end, width, height)
    max_frames = (
        None
        if counting.max_seconds is None
        else math.ceil(counting.max_seconds * processed_fps)
    )
    output = counting.output_video
    logger.info(
        "%s: %dx%d @ %.2f FPS, stride %d -> %.2f processed FPS, %s frames, line "
        "(%.0f, %.0f) -> (%.0f, %.0f), writing %s",
        config.video.path,
        width,
        height,
        info.fps,
        stride,
        processed_fps,
        max_frames or "all",
        start[0],
        start[1],
        end[0],
        end[1],
        output,
    )

    detection = config.detection
    detector = Detector(
        detection.weights,
        detection.classes,
        detection.confidence,
        detection.imgsz,
        detection.device,
    )
    tracker = VehicleTracker(config.tracking, processed_fps)
    time_scale = config.video.time_scale
    counter = LineCounter(
        start,
        end,
        counting.positive_direction,
        counting.negative_direction,
        counting.recount_cooldown_seconds,
        time_scale=time_scale,
    )

    writer: cv2.VideoWriter | None = None
    processed = 0
    started = time.perf_counter()
    try:
        for frame in read_frames(
            config.video.path, stride, config.video.resize_width, max_frames
        ):
            detections = apply_live_filters(
                detector.detect(frame.image), frame.image, detection
            )
            tracks = tracker.update(detections, frame.timestamp_s)
            for crossing in counter.update(tracks, frame.timestamp_s):
                log_crossing(crossing)
            canvas = draw_tracks(frame.image, tracks)
            canvas = draw_counting(
                canvas,
                start,
                end,
                counter.totals(),
                counting.positive_direction,
                counting.negative_direction,
            )
            stamp(canvas, frame)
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
    log_totals(counter, counting)


if __name__ == "__main__":
    main()
