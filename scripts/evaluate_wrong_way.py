"""Measure wrong-way precision and recall on labelled clip segments."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.analytics.homography import Homography
from traffic.analytics.line import anchor, to_pixels
from traffic.analytics.wrong_way import (
    LaneZone,
    WrongWayAlert,
    WrongWayDetector,
    WrongWayObservation,
)
from traffic.config import load_config
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.ingest.video_reader import VideoInfo, probe_video, read_frames
from traffic.tracking.tracker import VehicleTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroundTruthIncident:
    label: str
    lane: str
    start_s: float
    end_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument("--eval", default="configs/eval_wrong_way.yaml", type=Path)
    return parser.parse_args()


def load_eval_spec(path: Path) -> tuple[float, float, list[GroundTruthIncident]]:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    eval_seconds = float(raw["eval_seconds"])
    tolerance_s = float(raw.get("match_tolerance_s", 1.5))
    incidents = [
        GroundTruthIncident(
            label=str(item["label"]),
            lane=str(item["lane"]),
            start_s=float(item["start_s"]),
            end_s=float(item["end_s"]),
        )
        for item in raw.get("incidents", [])
    ]
    return eval_seconds, tolerance_s, incidents


def frame_size(info: VideoInfo, resize_width: int | None) -> tuple[int, int]:
    if resize_width is None or resize_width == info.width:
        return info.width, info.height
    return resize_width, max(1, round(info.height * resize_width / info.width))


def match_alerts(
    alerts: list[WrongWayAlert],
    ground_truth: list[GroundTruthIncident],
    tolerance_s: float,
) -> tuple[int, int, int]:
    """One-to-one match predicted alerts to ground-truth time windows in the same lane."""
    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    for alert in alerts:
        found_idx: int | None = None
        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt or gt.lane != alert.lane_name:
                continue
            if (gt.start_s - tolerance_s) <= alert.timestamp_s <= (gt.end_s + tolerance_s):
                found_idx = idx
                break
        if found_idx is not None:
            matched_gt.add(found_idx)
            tp += 1
            logger.info(
                "TP: alert #%d (%s) at t=%.2fs in %s matched '%s'",
                alert.track_id,
                alert.class_name,
                alert.timestamp_s,
                alert.lane_name,
                ground_truth[found_idx].label,
            )
        else:
            fp += 1
            logger.info(
                "FP: alert #%d (%s) at t=%.2fs in %s (%.2fm, %d frames)",
                alert.track_id,
                alert.class_name,
                alert.timestamp_s,
                alert.lane_name,
                alert.opposing_distance_m,
                alert.streak_frames,
            )

    fn = len(ground_truth) - len(matched_gt)
    for idx, gt in enumerate(ground_truth):
        if idx not in matched_gt:
            logger.info(
                "FN: missed '%s' in %s [%.1f-%.1fs]",
                gt.label,
                gt.lane,
                gt.start_s,
                gt.end_s,
            )
    return tp, fp, fn


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    eval_seconds, tolerance_s, ground_truth = load_eval_spec(args.eval)

    if config.wrong_way.road_type == "two_way":
        logger.info(
            "Two-way road: wrong-way detection is off. Opposite-direction travel is legal."
        )
        return

    info = probe_video(config.video.path)
    processed_fps = info.fps / config.video.stride
    width, height = frame_size(info, config.video.resize_width)
    max_frames = math.ceil(eval_seconds * processed_fps)

    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    lanes = [
        LaneZone(
            name=lane.name,
            polygon=tuple(to_pixels(pt, width, height) for pt in lane.polygon),
            allowed_direction=lane.allowed_direction,
        )
        for lane in config.wrong_way.lanes
    ]
    detector = Detector(
        config.detection.weights,
        config.detection.classes,
        config.detection.confidence,
        config.detection.imgsz,
        config.detection.device,
    )
    tracker = VehicleTracker(config.tracking, processed_fps)
    wrong_way = WrongWayDetector(
        lanes,
        min_consecutive_frames=config.wrong_way.min_consecutive_frames,
        min_step_m=config.wrong_way.min_step_m,
        min_total_distance_m=config.wrong_way.min_total_distance_m,
        opposing_cos_threshold=config.wrong_way.opposing_cos_threshold,
    )

    for frame in read_frames(
        config.video.path, config.video.stride, config.video.resize_width, max_frames
    ):
        detections = apply_live_filters(
            detector.detect(frame.image), frame.image, config.detection
        )
        tracks = tracker.update(detections, frame.timestamp_s)
        obs = [
            WrongWayObservation(
                track_id=t.track_id,
                class_name=t.detection.class_name,
                lane_point=anchor(t.detection.xyxy),
                motion_point=homography.project_box(t.detection.xyxy),
            )
            for t in tracks
        ]
        wrong_way.update(obs, frame.timestamp_s)

    tp, fp, fn = match_alerts(wrong_way.alerts, ground_truth, tolerance_s)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    logger.info(
        "Wrong-way evaluation (0-%.0fs): TP=%d FP=%d FN=%d | Precision=%.1f%% | Recall=%.1f%%",
        eval_seconds,
        tp,
        fp,
        fn,
        precision * 100.0,
        recall * 100.0,
    )


if __name__ == "__main__":
    main()
