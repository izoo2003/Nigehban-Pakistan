"""Compare SpeedEstimator against hand-timed ground-truth vehicles."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.analytics.homography import Homography
from traffic.analytics.line import anchor
from traffic.analytics.speed import SpeedEstimator
from traffic.config import load_config
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.ingest.video_reader import VideoInfo, probe_video, read_frames
from traffic.tracking.tracker import VehicleTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HandTimedVehicle:
    label: str
    track_id: int
    entry_s: float
    exit_s: float
    distance_m: float

    def ground_truth_kmh(self, time_scale: float = 1.0) -> float:
        real_dt_s = (self.exit_s - self.entry_s) * time_scale
        return (self.distance_m / real_dt_s) * 3.6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument("--eval", default="configs/eval_speed.yaml", type=Path)
    return parser.parse_args()


def load_eval_cases(path: Path) -> list[HandTimedVehicle]:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    items = raw.get("vehicles", [])
    if not isinstance(items, list) or not items:
        raise ValueError(f"No vehicles listed in {path}")
    cases: list[HandTimedVehicle] = []
    for item in items:
        cases.append(
            HandTimedVehicle(
                label=str(item["label"]),
                track_id=int(item["track_id"]),
                entry_s=float(item["entry_s"]),
                exit_s=float(item["exit_s"]),
                distance_m=float(item["distance_m"]),
            )
        )
    return cases


def frame_size(info: VideoInfo, resize_width: int | None) -> tuple[int, int]:
    if resize_width is None or resize_width == info.width:
        return info.width, info.height
    return resize_width, max(1, round(info.height * resize_width / info.width))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    cases = load_eval_cases(args.eval)

    info = probe_video(config.video.path)
    processed_fps = info.fps / config.video.stride
    width, height = frame_size(info, config.video.resize_width)
    max_s = max(case.exit_s for case in cases) + 1.0
    max_frames = math.ceil(max_s * processed_fps)

    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    detector = Detector(
        config.detection.weights,
        config.detection.classes,
        config.detection.confidence,
        config.detection.imgsz,
        config.detection.device,
    )
    tracker = VehicleTracker(config.tracking, processed_fps)
    time_scale = config.video.time_scale
    estimator = SpeedEstimator(
        window_seconds=config.speed.window_seconds,
        min_samples=config.speed.min_samples,
        min_displacement_m=config.speed.min_displacement_m,
        max_plausible_kmh=config.speed.max_plausible_kmh,
        smoothing_alpha=config.speed.smoothing_alpha,
        time_scale=time_scale,
    )

    readings_by_track: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for frame in read_frames(
        config.video.path, config.video.stride, config.video.resize_width, max_frames
    ):
        detections = apply_live_filters(
            detector.detect(frame.image), frame.image, config.detection
        )
        tracks = tracker.update(detections, frame.timestamp_s)
        projected = {}
        for track in tracks:
            pix = anchor(track.detection.xyxy)
            if homography.contains_image_point(pix):
                projected[track.track_id] = homography.image_to_world(pix)
            else:
                estimator.drop_track(track.track_id)
        for tid, reading in estimator.update(projected, frame.timestamp_s).items():
            readings_by_track[tid].append((frame.timestamp_s, reading.speed_kmh))

    abs_errors: list[float] = []
    rel_errors: list[float] = []
    for case in cases:
        window_vals = [
            kmh
            for t, kmh in readings_by_track.get(case.track_id, [])
            if (case.entry_s - 0.2) <= t <= (case.exit_s + 0.5)
        ]
        if not window_vals:
            logger.warning(
                "Track #%d (%s): no in-quad full-window speed readings found",
                case.track_id,
                case.label,
            )
            continue
        est_kmh = float(median(window_vals))
        gt_kmh = case.ground_truth_kmh(time_scale)
        abs_err = abs(est_kmh - gt_kmh)
        rel_err = (abs_err / gt_kmh) * 100.0
        abs_errors.append(abs_err)
        rel_errors.append(rel_err)
        video_dt = case.exit_s - case.entry_s
        logger.info(
            "%-28s #%2d | GT %5.1f km/h (%.2fm / %.2fs real) | Est %5.1f km/h | err %4.1f km/h (%4.1f%%)",
            case.label,
            case.track_id,
            gt_kmh,
            case.distance_m,
            video_dt * time_scale,
            est_kmh,
            abs_err,
            rel_err,
        )

    if not abs_errors:
        raise SystemExit("No hand-timed vehicles matched.")
    logger.info(
        "Evaluated %d/%d vehicles | Median abs error: %.2f km/h | Median rel error: %.1f%%",
        len(abs_errors),
        len(cases),
        median(abs_errors),
        median(rel_errors),
    )


if __name__ == "__main__":
    main()
