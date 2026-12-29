"""Project tracked vehicle bottom-centers onto road meters and save a top-down plot."""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.analytics.homography import Homography
from traffic.analytics.line import Point, to_pixels
from traffic.analytics.topdown import TopDownLane, render_topdown_plot
from traffic.config import load_config
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.ingest.video_reader import VideoInfo, probe_video, read_frames
from traffic.tracking.tracker import VehicleTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument(
        "--seconds",
        default=30.0,
        type=float,
        help="Seconds of video from the start to project (default: 30).",
    )
    parser.add_argument(
        "--output",
        default=Path("outputs/projection/topdown_tracks.png"),
        type=Path,
        help="Output path for the top-down debug plot.",
    )
    return parser.parse_args()


def frame_size(info: VideoInfo, resize_width: int | None) -> tuple[int, int]:
    if resize_width is None or resize_width == info.width:
        return info.width, info.height
    return resize_width, max(1, round(info.height * resize_width / info.width))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    info = probe_video(config.video.path)
    processed_fps = info.fps / config.video.stride
    width, height = frame_size(info, config.video.resize_width)
    max_frames = math.ceil(args.seconds * processed_fps)

    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    lanes = [
        TopDownLane(
            name=lane.name,
            polygon_m=tuple(
                homography.image_to_world(to_pixels(pt, width, height))
                for pt in lane.polygon
            ),
            allowed_direction=lane.allowed_direction,
        )
        for lane in config.wrong_way.lanes
    ]
    counting_line_m = (
        homography.image_to_world(to_pixels(config.counting.line.start, width, height)),
        homography.image_to_world(to_pixels(config.counting.line.end, width, height)),
    )

    detector = Detector(
        config.detection.weights,
        config.detection.classes,
        config.detection.confidence,
        config.detection.imgsz,
        config.detection.device,
    )
    tracker = VehicleTracker(config.tracking, processed_fps)

    trajectories: dict[int, list[Point]] = defaultdict(list)
    started = time.perf_counter()
    processed = 0
    for frame in read_frames(
        config.video.path, config.video.stride, config.video.resize_width, max_frames
    ):
        detections = apply_live_filters(
            detector.detect(frame.image), frame.image, config.detection
        )
        tracks = tracker.update(detections, frame.timestamp_s)
        for track in tracks:
            trajectories[track.track_id].append(
                homography.project_box(track.detection.xyxy)
            )
        processed += 1

    # Filter out single-point fragments so the debug plot highlights moving paths.
    plotted = {tid: pts for tid, pts in trajectories.items() if len(pts) >= 3}
    canvas = render_topdown_plot(
        plotted,
        calibration_quad_m=homography.world_points_m,
        lanes=lanes,
        counting_line_m=counting_line_m,
        title=f"Top-Down Road Projection ({args.seconds:.0f}s, {len(plotted)} tracks)",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), canvas)

    elapsed = time.perf_counter() - started
    logger.info(
        "Projected %d frames in %.1f s -> %d unique tracks (%d with >=3 points) -> %s",
        processed,
        elapsed,
        len(trajectories),
        len(plotted),
        args.output,
    )


if __name__ == "__main__":
    main()
