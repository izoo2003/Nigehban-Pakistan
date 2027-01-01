"""Time each pipeline stage and name the slowest one."""

from __future__ import annotations

import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.analytics.counter import Crossing, LineCounter
from traffic.analytics.draw import draw_counting, draw_lanes, draw_phase2_tracks
from traffic.analytics.homography import Homography
from traffic.analytics.line import Point, anchor, to_pixels
from traffic.analytics.speed import SpeedEstimator, SpeedReading
from traffic.analytics.wrong_way import (
    LaneZone,
    WrongWayAlert,
    WrongWayDetector,
    WrongWayObservation,
)
from traffic.config import PipelineConfig
from traffic.detection.detector import Detector
from traffic.detection.filters import apply_live_filters
from traffic.events.bus import BusMessage, EventBus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.publisher import EventPublisher
from traffic.events.recorder import EventRecorder, new_run_id
from traffic.events.store import SqliteEventStore
from traffic.events.writer import JsonlEventWriter, save_evidence_frame
from traffic.ingest.video_reader import Frame, VideoInfo, probe_video, read_frames
from traffic.pipeline.stats import percentile
from traffic.tracking.tracker import VehicleTracker

logger = logging.getLogger(__name__)

REQUIRED_STAGES = ("decode", "inference", "tracking", "events", "storage")
ALL_STAGES = REQUIRED_STAGES + ("draw", "video_write")
PROGRESS_EVERY = 300


@dataclass(frozen=True)
class StageStats:
    """Mean, median and p95 latency for one named stage."""

    name: str
    samples: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    share: float


@dataclass(frozen=True)
class ProfileResult:
    """Measured stage times for one profile run."""

    processed: int
    timed_frames: int
    warmup_frames: int
    elapsed_s: float
    fps: float
    events: int
    stored: int
    stages: tuple[StageStats, ...]
    required_bottleneck: str
    overall_bottleneck: str


class StageClock:
    """Collect per-frame millisecond samples for each named stage."""

    def __init__(self, stages: Sequence[str] = ALL_STAGES) -> None:
        self._samples: dict[str, list[float]] = {name: [] for name in stages}

    def add(self, stage: str, milliseconds: float) -> None:
        if stage not in self._samples:
            raise KeyError(f"Unknown profile stage: {stage}")
        if milliseconds < 0:
            raise ValueError(f"stage time must be >= 0, got {milliseconds}")
        self._samples[stage].append(milliseconds)

    def summarise(self) -> tuple[StageStats, ...]:
        means = {
            name: _mean(values) for name, values in self._samples.items() if values
        }
        if not means:
            raise ValueError("No timed frames were recorded")
        total = sum(means.values())
        stats: list[StageStats] = []
        for name, values in self._samples.items():
            if not values:
                raise ValueError(f"Stage {name!r} has no samples")
            mean_ms = means[name]
            stats.append(
                StageStats(
                    name=name,
                    samples=len(values),
                    mean_ms=mean_ms,
                    p50_ms=percentile(values, 0.50),
                    p95_ms=percentile(values, 0.95),
                    share=0.0 if total == 0 else mean_ms / total,
                )
            )
        return tuple(stats)


def bottleneck_stage(
    stages: Sequence[StageStats], names: Sequence[str] | None = None
) -> str:
    """Return the named stage with the largest mean latency."""
    chosen = [stage for stage in stages if names is None or stage.name in names]
    if not chosen:
        raise ValueError("No stages available to pick a bottleneck")
    slowest = chosen[0]
    for stage in chosen[1:]:
        if stage.mean_ms > slowest.mean_ms:
            slowest = stage
    return slowest.name


def write_report(path: Path, result: ProfileResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Pipeline profile",
        "",
        f"- Processed frames: {result.processed}",
        f"- Timed frames: {result.timed_frames} (warmup {result.warmup_frames})",
        f"- Elapsed: {result.elapsed_s:.1f} s ({result.fps:.1f} FPS)",
        f"- Events published: {result.events}",
        f"- Events stored: {result.stored}",
        f"- Required-stage bottleneck: `{result.required_bottleneck}`",
        f"- Overall bottleneck: `{result.overall_bottleneck}`",
        "",
        "| Stage | Samples | Mean ms | p50 ms | p95 ms | Share |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage in result.stages:
        lines.append(
            f"| {stage.name} | {stage.samples} | {stage.mean_ms:.2f} | "
            f"{stage.p50_ms:.2f} | {stage.p95_ms:.2f} | {stage.share:.1%} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_profile(config: PipelineConfig, bus: EventBus) -> ProfileResult:
    """Run the live analysis path and time each stage after warmup."""
    info = probe_video(config.video.path)
    stride = config.video.stride
    processed_fps = info.fps / stride
    width, height = _frame_size(info, config.video.resize_width)
    max_frames = math.ceil(config.profile.seconds * processed_fps)
    profile = config.profile

    _reset_sqlite(profile.db_path)
    detector = Detector(
        config.detection.weights,
        config.detection.classes,
        config.detection.confidence,
        config.detection.imgsz,
        config.detection.device,
    )
    tracker = VehicleTracker(config.tracking, processed_fps)
    line_start = to_pixels(config.counting.line.start, width, height)
    line_end = to_pixels(config.counting.line.end, width, height)
    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    pixel_lanes = _pixel_lanes(config, width, height)
    two_way = config.wrong_way.road_type == "two_way"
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
    evidence_dir = profile.evidence_dir / run_id
    track_classes: dict[int, Counter[str]] = defaultdict(Counter)
    clock = StageClock()
    writer: cv2.VideoWriter | None = None
    processed = 0
    stored = 0
    bus.create_group(profile.group)
    started = time.perf_counter()
    frames = read_frames(
        config.video.path, stride, config.video.resize_width, max_frames
    )

    logger.info(
        "Profiling %s for %.1f s (%d frames, warmup %d) on stream %s",
        config.video.path,
        profile.seconds,
        max_frames,
        profile.warmup_frames,
        profile.stream,
    )

    with (
        JsonlEventWriter(profile.jsonl_path, overwrite=True) as jsonl_writer,
        SqliteEventStore(profile.db_path) as store,
    ):
        try:
            while True:
                decode_started = time.perf_counter()
                frame = _next_frame(frames)
                decode_ms = _elapsed_ms(decode_started)
                if frame is None:
                    break

                infer_started = time.perf_counter()
                detections = apply_live_filters(
                    detector.detect(frame.image), frame.image, config.detection
                )
                infer_ms = _elapsed_ms(infer_started)

                track_started = time.perf_counter()
                tracks = tracker.update(detections, frame.timestamp_s)
                track_ms = _elapsed_ms(track_started)

                events_started = time.perf_counter()
                crossings = counter.update(tracks, frame.timestamp_s)
                projected: dict[int, Point] = {}
                observations: list[WrongWayObservation] = []
                for track in tracks:
                    pix_anchor = anchor(track.detection.xyxy)
                    world_pt = homography.image_to_world(pix_anchor)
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
                events_ms = _elapsed_ms(events_started)

                draw_started = time.perf_counter()
                canvas = draw_lanes(frame.image, pixel_lanes, None)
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
                _stamp(canvas, frame)
                draw_ms = _elapsed_ms(draw_started)

                emit_started = time.perf_counter()
                _emit_frame_events(
                    config=config,
                    frame=frame,
                    canvas=canvas,
                    crossings=crossings,
                    alerts=alerts,
                    speeds=speeds,
                    track_classes=track_classes,
                    recorder=recorder,
                    jsonl_writer=jsonl_writer,
                    publisher=publisher,
                    evidence_dir=evidence_dir,
                )
                events_ms += _elapsed_ms(emit_started)

                write_started = time.perf_counter()
                if writer is None:
                    writer = _open_writer(profile.output_video, processed_fps, canvas)
                writer.write(canvas)
                write_ms = _elapsed_ms(write_started)

                storage_started = time.perf_counter()
                stored += _store_available(
                    bus, store, profile.group, profile.consumer
                )
                storage_ms = _elapsed_ms(storage_started)

                processed += 1
                if processed > profile.warmup_frames:
                    clock.add("decode", decode_ms)
                    clock.add("inference", infer_ms)
                    clock.add("tracking", track_ms)
                    clock.add("events", events_ms)
                    clock.add("storage", storage_ms)
                    clock.add("draw", draw_ms)
                    clock.add("video_write", write_ms)
                if processed % PROGRESS_EVERY == 0:
                    logger.info(
                        "%d frames, video t=%.1f s, %.1f FPS so far",
                        processed,
                        frame.timestamp_s,
                        processed / (time.perf_counter() - started),
                    )
            stored += _drain_storage(bus, store, profile.group, profile.consumer)
        finally:
            if writer is not None:
                writer.release()

    elapsed = time.perf_counter() - started
    stages = clock.summarise()
    result = ProfileResult(
        processed=processed,
        timed_frames=processed - min(processed, profile.warmup_frames),
        warmup_frames=min(processed, profile.warmup_frames),
        elapsed_s=elapsed,
        fps=processed / elapsed if elapsed else 0.0,
        events=len(recorder.events),
        stored=stored,
        stages=stages,
        required_bottleneck=bottleneck_stage(stages, REQUIRED_STAGES),
        overall_bottleneck=bottleneck_stage(stages),
    )
    logger.info(
        "Profiled %d frames in %.1f s (%.1f FPS). Required bottleneck: %s. "
        "Overall bottleneck: %s",
        result.processed,
        result.elapsed_s,
        result.fps,
        result.required_bottleneck,
        result.overall_bottleneck,
    )
    for stage in result.stages:
        logger.info(
            "%s: mean %.2f ms, p50 %.2f ms, p95 %.2f ms, share %.1f%%",
            stage.name,
            stage.mean_ms,
            stage.p50_ms,
            stage.p95_ms,
            stage.share * 100.0,
        )
    return result


def profile_bus_config(config: PipelineConfig) -> PipelineConfig:
    """Point the event bus at the isolated profile stream."""
    return replace(
        config,
        event_bus=replace(config.event_bus, stream=config.profile.stream),
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _next_frame(frames: Iterator[Frame]) -> Frame | None:
    try:
        return next(frames)
    except StopIteration:
        return None


def _frame_size(info: VideoInfo, resize_width: int | None) -> tuple[int, int]:
    if resize_width is None or resize_width == info.width:
        return info.width, info.height
    return resize_width, max(1, round(info.height * resize_width / info.width))


def _pixel_lanes(config: PipelineConfig, width: int, height: int) -> list[LaneZone]:
    lanes: list[LaneZone] = []
    for lane in config.wrong_way.lanes:
        lanes.append(
            LaneZone(
                name=lane.name,
                polygon=tuple(to_pixels(pt, width, height) for pt in lane.polygon),
                allowed_direction=lane.allowed_direction,
            )
        )
    return lanes


def _stamp(image: NDArray[np.uint8], frame: Frame) -> None:
    text = f"t={frame.timestamp_s:6.1f}s  frame {frame.index}"
    origin = (10, image.shape[0] - 12)
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _open_writer(path: Path, fps: float, image: NDArray[np.uint8]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise OSError(f"OpenCV could not open a video writer for {path}")
    return writer


def _emit_frame_events(
    *,
    config: PipelineConfig,
    frame: Frame,
    canvas: NDArray[np.uint8],
    crossings: Sequence[Crossing],
    alerts: Sequence[WrongWayAlert],
    speeds: dict[int, SpeedReading],
    track_classes: dict[int, Counter[str]],
    recorder: EventRecorder,
    jsonl_writer: JsonlEventWriter,
    publisher: EventPublisher,
    evidence_dir: Path,
) -> None:
    for crossing in crossings:
        if recorder.has_incident(
            EventType.LINE_CROSSING, crossing.track_id, crossing.direction
        ):
            continue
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
            _emit(event, jsonl_writer, publisher)

    for alert in alerts:
        if recorder.has_incident(EventType.WRONG_WAY, alert.track_id, alert.lane_name):
            continue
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
            _emit(event, jsonl_writer, publisher)

    limit = config.speed.speed_limit_kmh
    if limit is None:
        return
    for track_id, reading in speeds.items():
        if reading.speed_kmh < limit or recorder.has_incident(
            EventType.OVERSPEED, track_id, "overspeed"
        ):
            continue
        cls_name = track_classes[track_id].most_common(1)[0][0]
        evidence_str = None
        if config.events.save_evidence:
            evidence_path = save_evidence_frame(
                canvas,
                evidence_dir,
                EventType.OVERSPEED,
                track_id,
                frame.timestamp_s,
                "overspeed",
            )
            evidence_str = str(evidence_path)
        event = recorder.record(
            event_type=EventType.OVERSPEED,
            track_id=track_id,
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
            _emit(event, jsonl_writer, publisher)


def _emit(
    event: TrafficEvent, jsonl_writer: JsonlEventWriter, publisher: EventPublisher
) -> None:
    jsonl_writer.write(event)
    publisher.publish(event)


def _store_available(
    bus: EventBus, store: SqliteEventStore, group: str, consumer: str
) -> int:
    pending = bus.read_pending(group, consumer, count=100)
    stored = _save_messages(bus, store, group, pending)
    fresh = bus.read(group, consumer, count=100, block_ms=0)
    stored += _save_messages(bus, store, group, fresh)
    return stored


def _drain_storage(
    bus: EventBus, store: SqliteEventStore, group: str, consumer: str
) -> int:
    stored = 0
    while True:
        pending = bus.read_pending(group, consumer, count=100)
        fresh = bus.read(group, consumer, count=100, block_ms=0)
        messages = [*pending, *fresh]
        if not messages:
            return stored
        stored += _save_messages(bus, store, group, messages)


def _save_messages(
    bus: EventBus,
    store: SqliteEventStore,
    group: str,
    messages: Sequence[BusMessage],
) -> int:
    if not messages:
        return 0
    events = [message.event for message in messages]
    stored = store.add(events)
    bus.ack(group, [message.message_id for message in messages])
    return stored


def _reset_sqlite(path: Path) -> None:
    for candidate in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
        if candidate.is_file():
            candidate.unlink()
