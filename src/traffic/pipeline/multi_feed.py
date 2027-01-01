"""Run several looped camera feeds through one shared detector."""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil

from traffic.analytics.counter import LineCounter
from traffic.analytics.homography import Homography
from traffic.analytics.line import Point, anchor, to_pixels
from traffic.analytics.speed import SpeedEstimator
from traffic.analytics.wrong_way import (
    LaneZone,
    WrongWayDetector,
    WrongWayObservation,
)
from traffic.config import FeedsConfig, PipelineConfig
from traffic.detection.detector import Detection, Detector
from traffic.detection.filters import apply_live_filters
from traffic.events.bus import EventBus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.publisher import EventPublisher
from traffic.events.recorder import EventRecorder, new_run_id
from traffic.events.writer import JsonlEventWriter
from traffic.ingest.frame_queue import FrameQueue, QueuedFrame
from traffic.ingest.video_reader import Frame, probe_video, read_frames_looped
from traffic.tracking.tracker import VehicleTracker

logger = logging.getLogger(__name__)

_GET_TIMEOUT_S = 0.05


@dataclass
class FeedRunResult:
    """Measured totals for one feed-count run."""

    feed_count: int
    elapsed_s: float
    processed: int
    fps: float
    paced_fps: float
    mean_lag_s: float
    max_lag_s: float
    drops: int
    cpu_percent: float
    process_cpu_percent: float
    ram_mb: float
    camera_ids: tuple[str, ...]
    events: int
    reasons: tuple[str, ...] = ()


@dataclass
class _Feed:
    camera_id: str
    queue: FrameQueue
    tracker: VehicleTracker
    counter: LineCounter
    speed: SpeedEstimator
    wrong_way: WrongWayDetector
    recorder: EventRecorder
    writer: JsonlEventWriter
    track_classes: dict[int, Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    processed: int = 0
    lags: list[float] = field(default_factory=list)


@dataclass
class _Samples:
    cpu: list[float] = field(default_factory=list)
    process_cpu: list[float] = field(default_factory=list)
    ram_mb: list[float] = field(default_factory=list)


def camera_ids(prefix: str, count: int) -> tuple[str, ...]:
    if count < 1:
        raise ValueError(f"feed count must be >= 1, got {count}")
    return tuple(f"{prefix}_{index}" for index in range(1, count + 1))


def saturation_reasons(result: FeedRunResult, feeds: FeedsConfig) -> tuple[str, ...]:
    """Return the config limits this run crossed. Empty means the PC kept up."""
    reasons: list[str] = []
    if result.cpu_percent >= feeds.max_cpu_percent:
        reasons.append(
            f"CPU {result.cpu_percent:.1f}% >= {feeds.max_cpu_percent:.1f}%"
        )
    if result.ram_mb >= feeds.max_ram_mb:
        reasons.append(f"RAM {result.ram_mb:.0f} MB >= {feeds.max_ram_mb:.0f} MB")
    if result.mean_lag_s >= feeds.max_lag_s:
        reasons.append(f"lag {result.mean_lag_s:.3f} s >= {feeds.max_lag_s:.3f} s")
    expected = result.paced_fps * result.feed_count
    ratio = result.fps / expected if expected > 0 else 0.0
    if ratio < feeds.min_fps_ratio:
        reasons.append(
            f"FPS ratio {ratio:.2f} < {feeds.min_fps_ratio:.2f} "
            f"({result.fps:.1f} / {expected:.1f})"
        )
    return tuple(reasons)


def frame_size(width: int, height: int, resize_width: int | None) -> tuple[int, int]:
    if resize_width is None or resize_width == width:
        return width, height
    return resize_width, max(1, round(height * resize_width / width))


def warmup_detector(detector: Detector, width: int, height: int) -> None:
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    detector.detect(blank)


def run_feed_count(
    config: PipelineConfig,
    detector: Detector,
    bus: EventBus,
    feed_count: int,
) -> FeedRunResult:
    """Run `feed_count` paced looped readers for `feeds.run_seconds`."""
    info = probe_video(config.video.path)
    width, height = frame_size(info.width, info.height, config.video.resize_width)
    processed_fps = info.fps / config.video.stride
    feeds_cfg = config.feeds
    run_id = new_run_id()
    publisher = EventPublisher(bus, config.event_bus.publish_retry_seconds)
    stop = threading.Event()
    feeds = [
        _build_feed(config, camera_id, width, height, processed_fps, run_id)
        for camera_id in camera_ids(feeds_cfg.camera_prefix, feed_count)
    ]
    readers = [
        threading.Thread(
            target=_read_loop,
            args=(config, feed, stop),
            name=f"reader-{feed.camera_id}",
            daemon=True,
        )
        for feed in feeds
    ]
    samples = _Samples()
    sampler = threading.Thread(
        target=_sample_load,
        args=(samples, feeds_cfg.sample_seconds, stop),
        name="load-sampler",
        daemon=True,
    )
    started = time.perf_counter()
    for reader in readers:
        reader.start()
    sampler.start()
    try:
        _consume(config, detector, feeds, publisher, started, feeds_cfg.run_seconds)
    finally:
        stop.set()
        for feed in feeds:
            feed.queue.close()
        for reader in readers:
            reader.join(timeout=2)
        sampler.join(timeout=2)
        for feed in feeds:
            feed.writer.close()
    elapsed = time.perf_counter() - started
    result = _summarise(feeds, feed_count, elapsed, processed_fps, samples)
    reasons = saturation_reasons(result, feeds_cfg)
    logger.info(
        "%d feed(s): %d frames in %.1f s (%.1f FPS), lag mean %.3f s max %.3f s, "
        "drops %d, CPU %.1f%%, RAM %.0f MB, events %d",
        feed_count,
        result.processed,
        result.elapsed_s,
        result.fps,
        result.mean_lag_s,
        result.max_lag_s,
        result.drops,
        result.cpu_percent,
        result.ram_mb,
        result.events,
    )
    return FeedRunResult(
        feed_count=result.feed_count,
        elapsed_s=result.elapsed_s,
        processed=result.processed,
        fps=result.fps,
        paced_fps=result.paced_fps,
        mean_lag_s=result.mean_lag_s,
        max_lag_s=result.max_lag_s,
        drops=result.drops,
        cpu_percent=result.cpu_percent,
        process_cpu_percent=result.process_cpu_percent,
        ram_mb=result.ram_mb,
        camera_ids=result.camera_ids,
        events=result.events,
        reasons=reasons,
    )


def write_report(path: Path, results: list[FeedRunResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Multi-feed load report",
        "",
        "| Feeds | FPS | Paced FPS/feed | Mean lag s | Max lag s | Drops | CPU % | RAM MB | Events | Saturated |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        saturated = "; ".join(result.reasons) if result.reasons else "no"
        lines.append(
            f"| {result.feed_count} | {result.fps:.2f} | {result.paced_fps:.2f} | "
            f"{result.mean_lag_s:.3f} | {result.max_lag_s:.3f} | {result.drops} | "
            f"{result.cpu_percent:.1f} | {result.ram_mb:.0f} | {result.events} | "
            f"{saturated} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_feed(
    config: PipelineConfig,
    camera_id: str,
    width: int,
    height: int,
    processed_fps: float,
    run_id: str,
) -> _Feed:
    return build_feed(
        config,
        camera_id,
        width,
        height,
        processed_fps,
        run_id,
        queue_size=config.feeds.queue_size,
        output_dir=config.feeds.output_dir,
    )


def build_feed(
    config: PipelineConfig,
    camera_id: str,
    width: int,
    height: int,
    processed_fps: float,
    run_id: str,
    *,
    queue_size: int,
    output_dir: Path,
) -> _Feed:
    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    line_start = to_pixels(config.counting.line.start, width, height)
    line_end = to_pixels(config.counting.line.end, width, height)
    jsonl_path = output_dir / run_id / f"{camera_id}.jsonl"
    return _Feed(
        camera_id=camera_id,
        queue=FrameQueue(queue_size),
        tracker=VehicleTracker(config.tracking, processed_fps),
        counter=LineCounter(
            line_start,
            line_end,
            config.counting.positive_direction,
            config.counting.negative_direction,
            config.counting.recount_cooldown_seconds,
            time_scale=config.video.time_scale,
        ),
        speed=SpeedEstimator(
            window_seconds=config.speed.window_seconds,
            min_samples=config.speed.min_samples,
            min_displacement_m=config.speed.min_displacement_m,
            max_plausible_kmh=config.speed.max_plausible_kmh,
            smoothing_alpha=config.speed.smoothing_alpha,
            time_scale=config.video.time_scale,
        ),
        wrong_way=WrongWayDetector(
            _pixel_lanes(config, homography, width, height),
            min_consecutive_frames=config.wrong_way.min_consecutive_frames,
            min_step_m=config.wrong_way.min_step_m,
            min_total_distance_m=config.wrong_way.min_total_distance_m,
            opposing_cos_threshold=config.wrong_way.opposing_cos_threshold,
        ),
        recorder=EventRecorder(camera_id, run_id),
        writer=JsonlEventWriter(jsonl_path, overwrite=True),
    )


def _pixel_lanes(
    config: PipelineConfig, homography: Homography, width: int, height: int
) -> list[LaneZone]:
    lanes: list[LaneZone] = []
    for lane in config.wrong_way.lanes:
        poly_px = tuple(to_pixels(pt, width, height) for pt in lane.polygon)
        lanes.append(
            LaneZone(
                name=lane.name,
                polygon=poly_px,
                allowed_direction=lane.allowed_direction,
            )
        )
    return lanes


def _read_loop(config: PipelineConfig, feed: _Feed, stop: threading.Event) -> None:
    origin = time.perf_counter()
    try:
        for frame in read_frames_looped(
            config.video.path, config.video.stride, config.video.resize_width
        ):
            if stop.is_set():
                break
            delay = origin + frame.timestamp_s - time.perf_counter()
            if delay > 0 and stop.wait(delay):
                break
            feed.queue.put(QueuedFrame(frame, time.perf_counter()))
    except Exception:
        logger.exception("Reader for %s failed", feed.camera_id)
        stop.set()
    finally:
        feed.queue.close()


def _consume(
    config: PipelineConfig,
    detector: Detector,
    feeds: list[_Feed],
    publisher: EventPublisher,
    started: float,
    run_seconds: float,
) -> None:
    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        *frame_size(
            probe_video(config.video.path).width,
            probe_video(config.video.path).height,
            config.video.resize_width,
        ),
    )
    two_way = config.wrong_way.road_type == "two_way"
    index = 0
    deadline = started + run_seconds
    while time.perf_counter() < deadline:
        item, feed = _next_frame(feeds, index)
        if item is None or feed is None:
            continue
        index = (feeds.index(feed) + 1) % len(feeds)
        _process_frame(config, detector, feed, item, homography, two_way, publisher)


def process_frame_detections(
    config: PipelineConfig,
    feed: _Feed,
    item: QueuedFrame,
    detections: list[Detection],
    homography: Homography,
    two_way: bool,
    publisher: EventPublisher,
) -> None:
    """Track, count and emit events for one frame whose boxes are already known."""
    frame = item.frame
    filtered = apply_live_filters(detections, frame.image, config.detection)
    tracks = feed.tracker.update(filtered, frame.timestamp_s)
    crossings = feed.counter.update(tracks, frame.timestamp_s)
    projected: dict[int, Point] = {}
    observations: list[WrongWayObservation] = []
    for track in tracks:
        pix_anchor = anchor(track.detection.xyxy)
        world_pt = homography.image_to_world(pix_anchor)
        feed.track_classes[track.track_id][track.detection.class_name] += 1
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
            feed.speed.drop_track(track.track_id)
    speeds = feed.speed.update(projected, frame.timestamp_s)
    alerts = [] if two_way else feed.wrong_way.update(observations, frame.timestamp_s)
    _emit_crossings(feed, publisher, frame, crossings, speeds)
    _emit_wrong_way(feed, publisher, frame, alerts)
    _emit_overspeed(config, feed, publisher, frame, speeds)
    feed.processed += 1
    feed.lags.append(time.perf_counter() - item.enqueued_at)


def _next_frame(
    feeds: list[_Feed], start: int
) -> tuple[QueuedFrame | None, _Feed | None]:
    for offset in range(len(feeds)):
        feed = feeds[(start + offset) % len(feeds)]
        item = feed.queue.get(0)
        if item is not None:
            return item, feed
    item = feeds[start % len(feeds)].queue.get(_GET_TIMEOUT_S)
    if item is not None:
        return item, feeds[start % len(feeds)]
    return None, None


def _process_frame(
    config: PipelineConfig,
    detector: Detector,
    feed: _Feed,
    item: QueuedFrame,
    homography: Homography,
    two_way: bool,
    publisher: EventPublisher,
) -> None:
    process_frame_detections(
        config,
        feed,
        item,
        detector.detect(item.frame.image),
        homography,
        two_way,
        publisher,
    )


def _emit_crossings(
    feed: _Feed,
    publisher: EventPublisher,
    frame: Frame,
    crossings: list,
    speeds: dict,
) -> None:
    for crossing in crossings:
        if feed.recorder.has_incident(
            EventType.LINE_CROSSING, crossing.track_id, crossing.direction
        ):
            continue
        details: dict[str, object] = {"direction": crossing.direction}
        reading = speeds.get(crossing.track_id)
        if reading is not None:
            details["speed_kmh"] = round(reading.speed_kmh, 1)
        event = feed.recorder.record(
            event_type=EventType.LINE_CROSSING,
            track_id=crossing.track_id,
            class_name=crossing.class_name,
            timestamp_s=crossing.timestamp_s,
            frame_index=frame.index,
            incident_key=crossing.direction,
            details=details,
        )
        _publish(feed, publisher, event)


def _emit_wrong_way(
    feed: _Feed, publisher: EventPublisher, frame: Frame, alerts: list
) -> None:
    for alert in alerts:
        if feed.recorder.has_incident(
            EventType.WRONG_WAY, alert.track_id, alert.lane_name
        ):
            continue
        event = feed.recorder.record(
            event_type=EventType.WRONG_WAY,
            track_id=alert.track_id,
            class_name=alert.class_name,
            timestamp_s=alert.timestamp_s,
            frame_index=frame.index,
            incident_key=alert.lane_name,
            details={
                "lane": alert.lane_name,
                "streak_frames": alert.streak_frames,
                "opposing_distance_m": round(alert.opposing_distance_m, 2),
                "heading_cos": round(alert.heading_cos, 3),
            },
        )
        _publish(feed, publisher, event)


def _emit_overspeed(
    config: PipelineConfig,
    feed: _Feed,
    publisher: EventPublisher,
    frame: Frame,
    speeds: dict,
) -> None:
    limit = config.speed.speed_limit_kmh
    if limit is None:
        return
    for track_id, reading in speeds.items():
        if reading.speed_kmh < limit or feed.recorder.has_incident(
            EventType.OVERSPEED, track_id, "overspeed"
        ):
            continue
        class_name = feed.track_classes[track_id].most_common(1)[0][0]
        event = feed.recorder.record(
            event_type=EventType.OVERSPEED,
            track_id=track_id,
            class_name=class_name,
            timestamp_s=frame.timestamp_s,
            frame_index=frame.index,
            incident_key="overspeed",
            details={
                "speed_kmh": round(reading.speed_kmh, 1),
                "speed_limit_kmh": limit,
            },
        )
        _publish(feed, publisher, event)


def _publish(
    feed: _Feed, publisher: EventPublisher, event: TrafficEvent | None
) -> None:
    if event is None:
        return
    feed.writer.write(event)
    publisher.publish(event)


def _sample_load(samples: _Samples, interval_s: float, stop: threading.Event) -> None:
    process = psutil.Process()
    process.cpu_percent(None)
    psutil.cpu_percent(None)
    while not stop.wait(interval_s):
        samples.cpu.append(psutil.cpu_percent(None))
        samples.process_cpu.append(process.cpu_percent(None))
        samples.ram_mb.append(process.memory_info().rss / (1024 * 1024))


def _summarise(
    feeds: list[_Feed],
    feed_count: int,
    elapsed_s: float,
    paced_fps: float,
    samples: _Samples,
) -> FeedRunResult:
    processed = sum(feed.processed for feed in feeds)
    lags = [lag for feed in feeds for lag in feed.lags]
    drops = sum(feed.queue.dropped for feed in feeds)
    events = sum(len(feed.recorder.events) for feed in feeds)
    return FeedRunResult(
        feed_count=feed_count,
        elapsed_s=elapsed_s,
        processed=processed,
        fps=(processed / elapsed_s) if elapsed_s else 0.0,
        paced_fps=paced_fps,
        mean_lag_s=(sum(lags) / len(lags)) if lags else 0.0,
        max_lag_s=max(lags) if lags else 0.0,
        drops=drops,
        cpu_percent=_mean(samples.cpu),
        process_cpu_percent=_mean(samples.process_cpu),
        ram_mb=max(samples.ram_mb) if samples.ram_mb else 0.0,
        camera_ids=tuple(feed.camera_id for feed in feeds),
        events=events,
    )


def _mean(values: list[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0
