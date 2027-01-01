"""Time the Phase 3 .pt model and the TensorRT engine on one GPU."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import PipelineConfig, load_config
from traffic.detection.batching import prepare_inference_batch
from traffic.detection.cuda import require_cuda
from traffic.detection.detector import Detector
from traffic.ingest.video_reader import read_frames
from traffic.pipeline.stats import percentile

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchTiming:
    model: str
    batch_size: int
    batches: int
    images: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    images_per_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def load_images(config: PipelineConfig) -> list[NDArray[np.uint8]]:
    needed = config.tensorrt.warmup + config.tensorrt.frames
    images = [
        frame.image
        for frame in read_frames(
            config.video.path,
            config.video.stride,
            config.video.resize_width,
            needed,
        )
    ]
    if len(images) <= config.tensorrt.warmup:
        raise ValueError(
            f"Video gave {len(images)} frames, need more than {config.tensorrt.warmup}"
        )
    return images


def time_model(
    detector: Detector,
    images: Sequence[NDArray[np.uint8]],
    *,
    model_name: str,
    batch_size: int,
    warmup: int,
    partial_batch: str,
) -> BatchTiming:
    warmup_images = list(images[:warmup])
    timed = list(images[warmup:])
    for start in range(0, len(warmup_images), batch_size):
        chunk = warmup_images[start : start + batch_size]
        prepared, _real = prepare_inference_batch(chunk, batch_size, partial_batch)
        detector.detect_batch(prepared)

    latencies_ms: list[float] = []
    batches = 0
    images_done = 0
    started_all = time.perf_counter()
    for start in range(0, len(timed), batch_size):
        chunk = timed[start : start + batch_size]
        prepared, real_count = prepare_inference_batch(
            chunk, batch_size, "run" if len(chunk) < batch_size else partial_batch
        )
        started = time.perf_counter()
        detector.detect_batch(prepared)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        batches += 1
        images_done += real_count
    elapsed = time.perf_counter() - started_all
    return BatchTiming(
        model=model_name,
        batch_size=batch_size,
        batches=batches,
        images=images_done,
        mean_ms=float(np.mean(latencies_ms)),
        p50_ms=percentile(latencies_ms, 0.50),
        p95_ms=percentile(latencies_ms, 0.95),
        images_per_s=images_done / elapsed if elapsed else 0.0,
    )


def write_report(path: Path, gpu_name: str, rows: Sequence[BatchTiming]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TensorRT throughput",
        "",
        f"- GPU: {gpu_name}",
        "",
        "| Model | Batch | Batches | Images | Mean ms | p50 ms | p95 ms | Images/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.model} | {row.batch_size} | {row.batches} | {row.images} | "
            f"{row.mean_ms:.2f} | {row.p50_ms:.2f} | {row.p95_ms:.2f} | "
            f"{row.images_per_s:.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    try:
        gpu_name = require_cuda()
    except RuntimeError as exc:
        sys.exit(str(exc))

    config = load_config(parse_args().config)
    tensorrt = config.tensorrt
    if not tensorrt.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {tensorrt.weights}")
    if not tensorrt.engine.is_file():
        raise FileNotFoundError(
            f"Engine not found: {tensorrt.engine}. Run scripts/export_tensorrt.py first."
        )

    images = load_images(config)
    logger.info(
        "Timing %d frames on %s after %d warmup frames",
        len(images) - tensorrt.warmup,
        gpu_name,
        tensorrt.warmup,
    )
    rows: list[BatchTiming] = []
    pt_detector = Detector(
        tensorrt.weights,
        config.detection.classes,
        config.detection.confidence,
        tensorrt.imgsz,
        "0",
    )
    rows.append(
        time_model(
            pt_detector,
            images,
            model_name=str(tensorrt.weights),
            batch_size=1,
            warmup=tensorrt.warmup,
            partial_batch="run",
        )
    )
    engine_detector = Detector(
        tensorrt.engine,
        config.detection.classes,
        config.detection.confidence,
        tensorrt.imgsz,
        "0",
    )
    for batch_size in tensorrt.batch_sizes:
        rows.append(
            time_model(
                engine_detector,
                images,
                model_name=str(tensorrt.engine),
                batch_size=batch_size,
                warmup=tensorrt.warmup,
                partial_batch=tensorrt.partial_batch,
            )
        )
    for row in rows:
        logger.info(
            "%s batch %d: mean %.2f ms, p95 %.2f ms, %.1f images/s",
            row.model,
            row.batch_size,
            row.mean_ms,
            row.p95_ms,
            row.images_per_s,
        )
    write_report(tensorrt.report_path, gpu_name, rows)
    logger.info("Wrote %s", tensorrt.report_path)


if __name__ == "__main__":
    main()
