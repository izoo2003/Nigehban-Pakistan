"""End-to-end pipeline: count, estimate speed, flag wrong-way, log JSONL, publish events."""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.analytics.counter import LineCounter
from traffic.analytics.draw import draw_counting, draw_lanes, draw_phase2_tracks
from traffic.analytics.homography import Homography
from traffic.analytics.line import Point, anchor, to_pixels
from traffic.analytics.speed import SpeedEstimator
from traffic.analytics.topdown import TopDownLane, render_topdown_plot
from traffic.analytics.wrong_way import (
    LaneZone,
    WrongWayDetector,
    WrongWayObservation,
)
from traffic.config import PipelineConfig, load_config
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.events.bus import EventBus, EventBusError
from traffic.events.bus_factory import create_event_bus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.publisher import EventPublisher
from traffic.events.recorder import EventRecorder, new_run_id
from traffic.events.writer import JsonlEventWriter, save_evidence_frame
from traffic.ingest.video_reader import (
    Frame,
    VideoInfo,
    probe_video,
    read_frames,
    read_frames_looped,
)
from traffic.tracking.expiry import expired_track_ids
from traffic.tracking.tracker import VehicleTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROGRESS_EVERY = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument(
        "--seconds",
        default=None,
        type=float,
        help="Override events.max_seconds for a shorter or longer run.",
    )
    parser.add_argument(
        "--weights",
        default=None,
        type=Path,
        help="Override detection.weights (e.g. models/yolo26n_openvino_model).",
    )
    parser.add_argument(
        "--soak",
        action="store_true",
        help="Loop the clip, prune finished tracks, and skip video and top-down output.",
    )
    parser.add_argument(
        "--wall-seconds",
        default=None,
        type=float,
        help="With --soak, stop after this many wall-clock seconds.",
    )
    return parser.parse_args()


def frame_size(info: VideoInfo, resize_width: int | None) -> tuple[int, int]:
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


def build_lanes(
    config: PipelineConfig,
    homography: Homography,
    width: int,
    height: int,
) -> tuple[list[LaneZone], list[TopDownLane], list[tuple[Point, Point]]]:
    pixel_lanes: list[LaneZone] = []
    topdown_lanes: list[TopDownLane] = []
    arrows_px: list[tuple[Point, Point]] = []

    for lane in config.wrong_way.lanes:
        poly_px = tuple(to_pixels(pt, width, height) for pt in lane.polygon)
        poly_m = tuple(homography.image_to_world(pt) for pt in poly_px)
        pixel_lanes.append(
            LaneZone(
                name=lane.name,
                polygon=poly_px,
                allowed_direction=lane.allowed_direction,
            )
        )
        topdown_lanes.append(
            TopDownLane(
                name=lane.name,
                polygon_m=poly_m,
                allowed_direction=lane.allowed_direction,
            )
        )
        cx = sum(pt[0] for pt in poly_m) / len(poly_m)
        cy = sum(pt[1] for pt in poly_m) / len(poly_m)
        ux, uy = lane.allowed_direction
        arrows_px.append(
            (
                homography.world_to_image((cx - ux * 1.0, cy - uy * 1.0)),
                homography.world_to_image((cx + ux * 1.0, cy + uy * 1.0)),
            )
        )
    return pixel_lanes, topdown_lanes, arrows_px


def emit(
    event: TrafficEvent, jsonl_writer: JsonlEventWriter, publisher: EventPublisher
) -> None:
    """Save the event locally first, so a bus failure cannot lose it."""
    jsonl_writer.write(event)
    publisher.publish(event)


def log_publish_summary(publisher: EventPublisher, jsonl_path: Path) -> None:
    logger.info(
        "Published %d event(s) to the bus, %d unpublished, %.3f s spent publishing",
        publisher.published,
        publisher.unpublished,
        publisher.seconds_spent,
    )
    if publisher.unpublished:
        logger.warning(
            "%d event(s) are only in %s. The next run overwrites it, so copy it now.",
            publisher.unpublished,
            jsonl_path,
        )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    bus = create_event_bus(config.event_bus)
    try:
        try:
            bus.ping()  # fail before the slow model load
        except EventBusError as exc:
            sys.exit(
                f"Event bus is not reachable: {exc}\n"
                "Start it with 'Start-Service Memurai', or set event_bus.backend: memory."
            )
        run(args, config, bus)
    finally:
        bus.close()


def run(args: argparse.Namespace, config: PipelineConfig, bus: EventBus) -> None:
    info = probe_video(config.video.path)
    stride = config.video.stride
    processed_fps = info.fps / stride
    width, height = frame_size(info, config.video.resize_width)

    if args.soak:
        max_frames = None
        wall_seconds = (
            args.wall_seconds
            if args.wall_seconds is not None
            else config.soak.duration_seconds
        )
        if wall_seconds <= 0:
            raise ValueError(f"--wall-seconds must be > 0, got {wall_seconds!r}")
    else:
        max_seconds = (
            args.seconds if args.seconds is not None else config.events.max_seconds
        )
        max_frames = None if max_seconds is None else math.ceil(max_seconds * processed_fps)
        wall_seconds = None
    write_video = not args.soak
    write_topdown = not args.soak
    prune_tracks = args.soak

    line_start = to_pixels(config.counting.line.start, width, height)
    line_end = to_pixels(config.counting.line.end, width, height)
    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    pixel_lanes, topdown_lanes, arrows_px = build_lanes(config, homography, width, height)
    two_way = config.wrong_way.road_type == "two_way"
    if two_way:
        arrows_px = None

    weights = args.weights if args.weights is not None else config.detection.weights
    detector = Detector(
        weights,
        config.detection.classes,
        config.detection.confidence,
        config.detection.imgsz,
        config.detection.device,
    )
    tracker = VehicleTracker(config.tracking, processed_fps)
    time_scale = config.video.time_scale
    counter = LineCounter(
        line_start,
        line_end,
        config.counting.positive_direction,
        config.counting.negative_direction,
        config.counting.recount_cooldown_seconds,
        time_scale=time_scale,
    )
    speed_estimator = SpeedEstimator(
        window_seconds=config.speed.window_seconds,
        min_samples=config.speed.min_samples,
        min_displacement_m=config.speed.min_displacement_m,
        max_plausible_kmh=config.speed.max_plausible_kmh,
        smoothing_alpha=config.speed.smoothing_alpha,
        time_scale=time_scale,
    )
    wrong_way = WrongWayDetector(
        pixel_lanes,
        min_consecutive_frames=config.wrong_way.min_consecutive_frames,
        min_step_m=config.wrong_way.min_step_m,
        min_total_distance_m=config.wrong_way.min_total_distance_m,
        opposing_cos_threshold=config.wrong_way.opposing_cos_threshold,
    )
    run_id = new_run_id()
    recorder = EventRecorder(config.video.camera_id, run_id)
    publisher = EventPublisher(bus, config.event_bus.publish_retry_seconds)
    evidence_dir = config.events.evidence_dir / run_id

    trajectories: dict[int, list[Point]] = defaultdict(list)
    track_classes: dict[int, Counter[str]] = defaultdict(Counter)
    last_seen_s: dict[int, float] = {}
    writer: cv2.VideoWriter | None = None
    processed = 0
    started = time.perf_counter()
    deadline = None if wall_seconds is None else started + wall_seconds
    frames = (
        read_frames_looped(
            config.video.path, stride, config.video.resize_width, max_frames
        )
        if args.soak
        else read_frames(
            config.video.path, stride, config.video.resize_width, max_frames
        )
    )

    logger.info(
        "Phase 2 analysis: %s (%dx%d @ %.2f FPS, stride %d -> %.2f FPS, %s frames) -> %s",
        config.video.path,
        width,
        height,
        info.fps,
        stride,
        processed_fps,
        max_frames or "all",
        config.events.jsonl_path,
    )
    if args.soak:
        logger.info(
            "Soak mode: looping video, pruning finished tracks, wall clock %.1f s",
            wall_seconds,
        )
    logger.info("Road type: %s", config.wrong_way.road_type)
    logger.info(
        "Camera %s, run %s, event bus: %s",
        config.video.camera_id,
        run_id,
        config.event_bus.backend,
    )

    with JsonlEventWriter(config.events.jsonl_path, overwrite=True) as jsonl_writer:
        try:
            for frame in frames:
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                detections = apply_live_filters(
                    detector.detect(frame.image), frame.image, config.detection
                )
                tracks = tracker.update(detections, frame.timestamp_s)
                crossings = counter.update(tracks, frame.timestamp_s)

                projected: dict[int, Point] = {}
                observations: list[WrongWayObservation] = []
                for track in tracks:
                    last_seen_s[track.track_id] = frame.timestamp_s
                    pix_anchor = anchor(track.detection.xyxy)
                    world_pt = homography.image_to_world(pix_anchor)
                    trajectories[track.track_id].append(world_pt)
                    track_classes[track.track_id][track.detection.class_name] += 1
                    observations.append(
                        WrongWayObservation(
                            track_id=track.track_id,
                            class_name=track.detection.class_name,
                            lane_point=pix_anchor,
                            motion_point=world_pt,
                        )
                    )
                    if homography.contains_image_point(pix_anchor):
                        projected[track.track_id] = world_pt
                    else:
                        speed_estimator.drop_track(track.track_id)

                speeds = speed_estimator.update(projected, frame.timestamp_s)
                alerts = (
                    []
                    if two_way
                    else wrong_way.update(observations, frame.timestamp_s)
                )

                canvas = draw_lanes(frame.image, pixel_lanes, arrows_px)
                canvas = draw_phase2_tracks(
                    canvas, tracks, speeds, wrong_way.flagged_track_ids
                )
                canvas = draw_counting(
                    canvas,
                    line_start,
                    line_end,
                    counter.totals(),
                    config.counting.positive_direction,
                    config.counting.negative_direction,
                )
                stamp(canvas, frame)

                for crossing in crossings:
                    if not recorder.has_incident(
                        EventType.LINE_CROSSING, crossing.track_id, crossing.direction
                    ):
                        reading = speeds.get(crossing.track_id)
                        details: dict[str, object] = {"direction": crossing.direction}
                        if reading is not None:
                            details["speed_kmh"] = round(reading.speed_kmh, 1)
                        event = recorder.record(
                            event_type=EventType.LINE_CROSSING,
                            track_id=crossing.track_id,
                            class_name=crossing.class_name,
                            timestamp_s=crossing.timestamp_s,
                            frame_index=frame.index,
                            incident_key=crossing.direction,
                            details=details,
                        )
                        if event is not None:
                            emit(event, jsonl_writer, publisher)

                for alert in alerts:
                    if not recorder.has_incident(
                        EventType.WRONG_WAY, alert.track_id, alert.lane_name
                    ):
                        evidence_str: str | None = None
                        if config.events.save_evidence:
                            evidence_path = save_evidence_frame(
                                canvas,
                                evidence_dir,
                                EventType.WRONG_WAY,
                                alert.track_id,
                                alert.timestamp_s,
                                alert.lane_name,
                            )
                            evidence_str = str(evidence_path)
                        event = recorder.record(
                            event_type=EventType.WRONG_WAY,
                            track_id=alert.track_id,
                            class_name=alert.class_name,
                            timestamp_s=alert.timestamp_s,
                            frame_index=frame.index,
                            incident_key=alert.lane_name,
                            evidence_frame=evidence_str,
                            details={
                                "lane": alert.lane_name,
                                "streak_frames": alert.streak_frames,
                                "opposing_distance_m": round(alert.opposing_distance_m, 2),
                                "heading_cos": round(alert.heading_cos, 3),
                            },
                        )
                        if event is not None:
                            emit(event, jsonl_writer, publisher)
                            logger.info(
                                "WRONG WAY t=%5.2f s  #%d %s in %s (%.1f m, %d frames)",
                                alert.timestamp_s,
                                alert.track_id,
                                alert.class_name,
                                alert.lane_name,
                                alert.opposing_distance_m,
                                alert.streak_frames,
                            )

                limit = config.speed.speed_limit_kmh
                if limit is not None:
                    for tid, reading in speeds.items():
                        if reading.speed_kmh >= limit and not recorder.has_incident(
                            EventType.OVERSPEED, tid, "overspeed"
                        ):
                            cls_name = track_classes[tid].most_common(1)[0][0]
                            evidence_str = None
                            if config.events.save_evidence:
                                evidence_path = save_evidence_frame(
                                    canvas,
                                    evidence_dir,
                                    EventType.OVERSPEED,
                                    tid,
                                    frame.timestamp_s,
                                    "overspeed",
                                )
                                evidence_str = str(evidence_path)
                            event = recorder.record(
                                event_type=EventType.OVERSPEED,
                                track_id=tid,
                                class_name=cls_name,
                                timestamp_s=frame.timestamp_s,
                                frame_index=frame.index,
                                incident_key="overspeed",
                                evidence_frame=evidence_str,
                                details={
                                    "speed_kmh": round(reading.speed_kmh, 1),
                                    "speed_limit_kmh": limit,
                                },
                            )
                            if event is not None:
                                emit(event, jsonl_writer, publisher)
                                logger.info(
                                    "OVERSPEED t=%5.2f s  #%d %s %.1f km/h (limit %.0f)",
                                    frame.timestamp_s,
                                    tid,
                                    cls_name,
                                    reading.speed_kmh,
                                    limit,
                                )

                if write_video:
                    if writer is None:
                        writer = open_writer(
                            config.events.output_video, processed_fps, canvas
                        )
                    writer.write(canvas)
                if prune_tracks:
                    for track_id in expired_track_ids(
                        last_seen_s,
                        frame.timestamp_s,
                        config.tracking.lost_track_seconds,
                    ):
                        last_seen_s.pop(track_id, None)
                        trajectories.pop(track_id, None)
                        track_classes.pop(track_id, None)
                        speed_estimator.drop_track(track_id)
                        counter.drop_track(track_id)
                        wrong_way.drop_track(track_id)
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

    if write_topdown:
        plotted = {tid: pts for tid, pts in trajectories.items() if len(pts) >= 3}
        medians = speed_estimator.all_track_medians()
        labels = {
            tid: (
                f"#{tid} {medians[tid]:.0f}km/h"
                + (" WW" if tid in wrong_way.flagged_track_ids else "")
            )
            if tid in medians
            else f"#{tid}"
            for tid in plotted
        }
        counting_line_m = (
            homography.image_to_world(line_start),
            homography.image_to_world(line_end),
        )
        topdown = render_topdown_plot(
            plotted,
            calibration_quad_m=homography.world_points_m,
            lanes=topdown_lanes,
            counting_line_m=counting_line_m,
            wrong_way_ids=wrong_way.flagged_track_ids,
            track_labels=labels,
            title=(
                f"Phase 2 Top-Down Trajectories ({processed} frames, {len(plotted)} tracks)"
            ),
        )
        config.events.topdown_image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(config.events.topdown_image), topdown)

    elapsed = time.perf_counter() - started
    by_type = Counter(ev.event_type.value for ev in recorder.events)
    video_out = config.events.output_video if write_video else "skipped"
    topdown_out = config.events.topdown_image if write_topdown else "skipped"
    logger.info(
        "Processed %d frames in %.1f s (%.1f FPS) -> video %s, topdown %s, events %s (%d unique: %s)",
        processed,
        elapsed,
        processed / elapsed if elapsed else 0.0,
        video_out,
        topdown_out,
        config.events.jsonl_path,
        len(recorder.events),
        dict(by_type),
    )
    log_publish_summary(publisher, config.events.jsonl_path)


if __name__ == "__main__":
    main()
