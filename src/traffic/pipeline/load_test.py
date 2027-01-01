"""GPU multi-feed load test with batched TensorRT inference."""

from __future__ import annotations

import logging
import multiprocessing as mp
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from traffic.analytics.homography import Homography
from traffic.config import LoadTestConfig, PipelineConfig, load_config
from traffic.detection.batching import (
    collect_cross_stream_batch,
    prepare_inference_batch,
    should_run_batch,
    split_batch_detections,
)
from traffic.detection.detector import Detector
from traffic.events.memory_bus import InMemoryEventBus
from traffic.events.publisher import EventPublisher
from traffic.events.recorder import new_run_id
from traffic.ingest.frame_queue import FrameQueue, QueuedFrame
from traffic.ingest.video_reader import Frame, probe_video, read_frames_looped
from traffic.pipeline.multi_feed import (
    _Feed,
    build_feed,
    camera_ids,
    frame_size,
    process_frame_detections,
)
from traffic.pipeline.stats import percentile

logger = logging.getLogger(__name__)

_GET_TIMEOUT_S = 0.05
_HOLD_TIMEOUT_S = 0.02
_NVIDIA_SMI = (
    "nvidia-smi",
    "--query-gpu=utilization.gpu",
    "--format=csv,noheader,nounits",
)


@dataclass(frozen=True)
class WorkerShardResult:
    """Totals from one load-test worker."""

    processed: int
    lags: tuple[float, ...]
    drops: int
    events: int
    consume_s: float


@dataclass(frozen=True)
class LoadLevelResult:
    """Measured totals for one feed-count run."""

    feed_count: int
    workers: int
    elapsed_s: float
    processed: int
    fps: float
    paced_fps: float
    p95_lag_s: float
    mean_lag_s: float
    max_lag_s: float
    drops: int
    drop_ratio: float
    gpu_percent_mean: float | None
    gpu_percent_p95: float | None
    events: int
    retried_with_more_workers: bool = False


def assign_feeds(ids: Sequence[str], worker_count: int) -> tuple[tuple[str, ...], ...]:
    """Give each worker a round-robin share of the camera IDs."""
    if worker_count < 1:
        raise ValueError(f"worker_count must be >= 1, got {worker_count}")
    if not ids:
        raise ValueError("assign_feeds needs at least one camera ID")
    buckets: list[list[str]] = [[] for _ in range(worker_count)]
    for index, camera_id in enumerate(ids):
        buckets[index % worker_count].append(camera_id)
    return tuple(tuple(bucket) for bucket in buckets if bucket)


def parse_gpu_percent(text: str) -> float:
    """Read one nvidia-smi utilization sample."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    token = line.replace("%", "").split(",")[0].strip()
    if not token:
        raise ValueError("nvidia-smi output is empty")
    value = float(token)
    if not 0 <= value <= 100:
        raise ValueError(f"GPU percent must be from 0 to 100, got {value}")
    return value


def read_gpu_percent() -> float | None:
    """Return current GPU utilization, or None if nvidia-smi is unavailable."""
    try:
        completed = subprocess.run(
            list(_NVIDIA_SMI),
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        return None
    try:
        return parse_gpu_percent(completed.stdout)
    except ValueError:
        return None


def fanout_frame(
    queues: Sequence[FrameQueue], frame: Frame, enqueued_at: float
) -> None:
    """Give every simulated feed its own copy of one decoded frame."""
    for queue in queues:
        copied = Frame(frame.index, frame.timestamp_s, frame.image.copy())
        queue.put(QueuedFrame(copied, enqueued_at))


def warmup_engine(detector: Detector, width: int, height: int, batch_size: int) -> None:
    """Run one padded TensorRT batch so later calls keep a stable input shape."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    detector.detect_batch([blank] * batch_size)


def drop_ratio(processed: int, drops: int) -> float:
    total = processed + drops
    if total <= 0:
        return 0.0
    return drops / total


def should_add_worker(
    result: LoadLevelResult, config: LoadTestConfig, workers: int
) -> bool:
    """Add a worker only when the run is behind and the GPU still looks idle."""
    if workers >= config.max_workers:
        return False
    if result.gpu_percent_mean is None:
        return False
    expected = result.paced_fps * result.feed_count
    fps_ratio = result.fps / expected if expected > 0 else 0.0
    overloaded = (
        result.p95_lag_s >= config.max_p95_lag_s
        or result.drop_ratio >= config.max_drop_ratio
        or fps_ratio < config.min_fps_ratio
    )
    gpu_idle = result.gpu_percent_mean < config.gpu_idle_percent
    return overloaded and gpu_idle


def write_report(
    path: Path, gpu_name: str, results: Sequence[LoadLevelResult]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 5.4 GPU load test",
        "",
        f"- GPU: {gpu_name}",
        "- Spending cap: $0, free Colab GPU",
        "",
        "| Feeds | Workers | Processed | FPS | p95 lag s | Drops | Drop ratio | GPU mean % | GPU p95 % | Events | Retried |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        gpu_mean = (
            f"{result.gpu_percent_mean:.1f}"
            if result.gpu_percent_mean is not None
            else "n/a"
        )
        gpu_p95 = (
            f"{result.gpu_percent_p95:.1f}"
            if result.gpu_percent_p95 is not None
            else "n/a"
        )
        retried = "yes" if result.retried_with_more_workers else "no"
        lines.append(
            f"| {result.feed_count} | {result.workers} | {result.processed} | "
            f"{result.fps:.2f} | {result.p95_lag_s:.3f} | {result.drops} | "
            f"{result.drop_ratio:.3f} | {gpu_mean} | {gpu_p95} | {result.events} | "
            f"{retried} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_load_test(
    config: PipelineConfig, gpu_name: str, config_path: Path
) -> list[LoadLevelResult]:
    """Run each configured feed count, adding a worker when the rule says so."""
    load = config.load_test
    if not load.engine.is_file():
        raise FileNotFoundError(f"TensorRT engine not found: {load.engine}")
    workers = load.start_workers
    results: list[LoadLevelResult] = []
    for feed_count in load.feed_counts:
        result = run_feed_level(config, feed_count, workers, config_path)
        if should_add_worker(result, load, workers):
            logger.info(
                "%d feeds with %d worker(s): p95 %.3f s, drops %d, GPU %.1f%%. "
                "Adding a worker.",
                feed_count,
                workers,
                result.p95_lag_s,
                result.drops,
                result.gpu_percent_mean or 0.0,
            )
            results.append(
                LoadLevelResult(
                    feed_count=result.feed_count,
                    workers=result.workers,
                    elapsed_s=result.elapsed_s,
                    processed=result.processed,
                    fps=result.fps,
                    paced_fps=result.paced_fps,
                    p95_lag_s=result.p95_lag_s,
                    mean_lag_s=result.mean_lag_s,
                    max_lag_s=result.max_lag_s,
                    drops=result.drops,
                    drop_ratio=result.drop_ratio,
                    gpu_percent_mean=result.gpu_percent_mean,
                    gpu_percent_p95=result.gpu_percent_p95,
                    events=result.events,
                    retried_with_more_workers=True,
                )
            )
            workers += 1
            result = run_feed_level(config, feed_count, workers, config_path)
        results.append(result)
        logger.info(
            "%d feeds, %d worker(s): %.1f FPS, p95 lag %.3f s, drops %d, "
            "GPU mean %s, events %d",
            result.feed_count,
            result.workers,
            result.fps,
            result.p95_lag_s,
            result.drops,
            (
                f"{result.gpu_percent_mean:.1f}%"
                if result.gpu_percent_mean is not None
                else "n/a"
            ),
            result.events,
        )
    write_report(load.report_path, gpu_name, results)
    logger.info("Wrote %s", load.report_path)
    return results


def run_feed_level(
    config: PipelineConfig, feed_count: int, workers: int, config_path: Path
) -> LoadLevelResult:
    ids = camera_ids(config.load_test.camera_prefix, feed_count)
    shards = assign_feeds(ids, min(workers, feed_count))
    gpu_samples: list[float] = []
    stop = threading.Event()
    sampler = threading.Thread(
        target=_sample_gpu,
        args=(gpu_samples, config.load_test.sample_seconds, stop),
        name="gpu-sampler",
        daemon=True,
    )
    started = time.perf_counter()
    sampler.start()
    try:
        shard_results = _run_shards(config, shards, config_path)
    finally:
        stop.set()
        sampler.join(timeout=2)
    elapsed = time.perf_counter() - started
    return _summarise_level(
        config, feed_count, len(shards), elapsed, shard_results, gpu_samples
    )


def run_worker_shard(
    config_path: str,
    camera_id_list: tuple[str, ...],
    engine: str,
) -> WorkerShardResult:
    """Entry point for a spawned worker process. CUDA starts in this process."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(config_path)
    return _run_shard(config, camera_id_list, Path(engine))


def _run_shards(
    config: PipelineConfig,
    shards: tuple[tuple[str, ...], ...],
    config_path: Path,
) -> list[WorkerShardResult]:
    if len(shards) == 1:
        return [_run_shard(config, shards[0], config.load_test.engine)]
    context = mp.get_context("spawn")
    engine = str(config.load_test.engine)
    config_text = str(config_path)
    with context.Pool(processes=len(shards)) as pool:
        jobs = [
            pool.apply_async(run_worker_shard, (config_text, shard, engine))
            for shard in shards
        ]
        return [job.get() for job in jobs]


def _run_shard(
    config: PipelineConfig,
    camera_id_list: Sequence[str],
    engine: Path,
) -> WorkerShardResult:
    load = config.load_test
    info = probe_video(config.video.path)
    width, height = frame_size(info.width, info.height, config.video.resize_width)
    processed_fps = info.fps / config.video.stride
    detector = Detector(
        engine,
        config.detection.classes,
        config.detection.confidence,
        load.imgsz,
        "0",
    )
    warmup_engine(detector, width, height, load.max_batch)
    bus = InMemoryEventBus(config.event_bus.max_length)
    publisher = EventPublisher(bus, config.event_bus.publish_retry_seconds)
    run_id = new_run_id()
    feeds = [
        build_feed(
            config,
            camera_id,
            width,
            height,
            processed_fps,
            run_id,
            queue_size=load.queue_size,
            output_dir=load.output_dir,
        )
        for camera_id in camera_id_list
    ]
    stop = threading.Event()
    reader = threading.Thread(
        target=_shared_read_loop,
        args=(config, feeds, stop),
        name=f"reader-{camera_id_list[0]}",
        daemon=True,
    )
    started = time.perf_counter()
    reader.start()
    try:
        _consume_batched(config, detector, feeds, publisher, started, load.run_seconds)
    finally:
        stop.set()
        for feed in feeds:
            feed.queue.close()
        reader.join(timeout=2)
        for feed in feeds:
            feed.writer.close()
        bus.close()
    consume_s = time.perf_counter() - started
    return WorkerShardResult(
        processed=sum(feed.processed for feed in feeds),
        lags=tuple(lag for feed in feeds for lag in feed.lags),
        drops=sum(feed.queue.dropped for feed in feeds),
        events=sum(len(feed.recorder.events) for feed in feeds),
        consume_s=consume_s,
    )


def _shared_read_loop(
    config: PipelineConfig, feeds: list[_Feed], stop: threading.Event
) -> None:
    """Decode the clip once and pace copies into every feed queue."""
    origin = time.perf_counter()
    queues = [feed.queue for feed in feeds]
    try:
        for frame in read_frames_looped(
            config.video.path, config.video.stride, config.video.resize_width
        ):
            if stop.is_set():
                break
            delay = origin + frame.timestamp_s - time.perf_counter()
            if delay > 0 and stop.wait(delay):
                break
            fanout_frame(queues, frame, time.perf_counter())
    except Exception:
        logger.exception("Shared reader failed")
        stop.set()
    finally:
        for feed in feeds:
            feed.queue.close()


def _consume_batched(
    config: PipelineConfig,
    detector: Detector,
    feeds: list[_Feed],
    publisher: EventPublisher,
    started: float,
    run_seconds: float,
) -> None:
    load = config.load_test
    info = probe_video(config.video.path)
    width, height = frame_size(info.width, info.height, config.video.resize_width)
    homography = Homography.from_normalized(
        config.calibration.image_points,
        config.calibration.world_points_m,
        width,
        height,
    )
    two_way = config.wrong_way.road_type == "two_way"
    feeds_by_id = {feed.camera_id: feed for feed in feeds}
    order = [feed.camera_id for feed in feeds]
    pending: dict[str, QueuedFrame] = {}
    index = 0
    hold_deadline: float | None = None
    deadline = started + run_seconds
    while time.perf_counter() < deadline:
        rotated = order[index:] + order[:index]
        for camera_id in rotated:
            if len(pending) >= load.max_batch:
                break
            if camera_id in pending:
                continue
            item = feeds_by_id[camera_id].queue.get(0)
            if item is not None:
                pending[camera_id] = item
        if not pending:
            feed = feeds[index % len(feeds)]
            item = feed.queue.get(_GET_TIMEOUT_S)
            if item is not None:
                pending[feed.camera_id] = item
            continue
        timed_out = hold_deadline is not None and time.perf_counter() >= hold_deadline
        if not should_run_batch(
            len(pending), load.max_batch, load.partial_batch, timed_out=timed_out
        ):
            if hold_deadline is None:
                hold_deadline = time.perf_counter() + _HOLD_TIMEOUT_S
            time.sleep(0.005)
            continue
        hold_deadline = None
        collected = collect_cross_stream_batch(pending, rotated, load.max_batch)
        images = [pending[entry.stream_id].frame.image for entry in collected]
        prepared, real_count = prepare_inference_batch(
            images, load.max_batch, load.partial_batch
        )
        detections = detector.detect_batch(prepared)[:real_count]
        stream_ids = [entry.stream_id for entry in collected]
        for camera_id, frame_detections in split_batch_detections(
            stream_ids, detections
        ):
            item = pending.pop(camera_id)
            process_frame_detections(
                config,
                feeds_by_id[camera_id],
                item,
                frame_detections,
                homography,
                two_way,
                publisher,
            )
        index = (index + 1) % len(feeds)


def _sample_gpu(
    samples: list[float], interval_s: float, stop: threading.Event
) -> None:
    while not stop.wait(interval_s):
        value = read_gpu_percent()
        if value is not None:
            samples.append(value)


def _summarise_level(
    config: PipelineConfig,
    feed_count: int,
    workers: int,
    elapsed_s: float,
    shards: Sequence[WorkerShardResult],
    gpu_samples: Sequence[float],
) -> LoadLevelResult:
    processed = sum(shard.processed for shard in shards)
    lags = [lag for shard in shards for lag in shard.lags]
    drops = sum(shard.drops for shard in shards)
    events = sum(shard.events for shard in shards)
    consume_s = max((shard.consume_s for shard in shards), default=0.0)
    info = probe_video(config.video.path)
    paced_fps = info.fps / config.video.stride
    gpu_mean = (sum(gpu_samples) / len(gpu_samples)) if gpu_samples else None
    gpu_p95 = percentile(gpu_samples, 0.95) if gpu_samples else None
    return LoadLevelResult(
        feed_count=feed_count,
        workers=workers,
        elapsed_s=elapsed_s,
        processed=processed,
        fps=(processed / consume_s) if consume_s else 0.0,
        paced_fps=paced_fps,
        p95_lag_s=percentile(lags, 0.95) if lags else 0.0,
        mean_lag_s=(sum(lags) / len(lags)) if lags else 0.0,
        max_lag_s=max(lags) if lags else 0.0,
        drops=drops,
        drop_ratio=drop_ratio(processed, drops),
        gpu_percent_mean=gpu_mean,
        gpu_percent_p95=gpu_p95,
        events=events,
    )
