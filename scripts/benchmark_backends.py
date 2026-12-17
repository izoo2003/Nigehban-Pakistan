"""Time each configured model on the same frames and compare their boxes."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import BenchmarkConfig, DetectionConfig, load_config
from traffic.detection.compare import match_detections
from traffic.detection.detector import Detection, Detector
from traffic.ingest.video_reader import read_frames

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    model: Path
    latencies_ms: list[float]
    stage_ms: dict[str, float]
    input_shape: tuple[int, ...]
    detections: list[list[Detection]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def run_model(
    model: Path,
    detection: DetectionConfig,
    bench: BenchmarkConfig,
    frames: list[NDArray[np.uint8]],
) -> RunResult:
    load_started = time.perf_counter()
    detector = Detector(
        model, detection.classes, detection.confidence, detection.imgsz, detection.device
    )
    logger.info("%s loaded in %.0f ms", model, (time.perf_counter() - load_started) * 1000)

    warmup, timed = frames[: bench.warmup], frames[bench.warmup :]
    first_ms = 0.0
    for i, image in enumerate(warmup):
        started = time.perf_counter()
        detector.detect(image)
        if i == 0:
            first_ms = (time.perf_counter() - started) * 1000
    logger.info("%s first call %.0f ms, %d warmup frames done", model, first_ms, len(warmup))

    latencies: list[float] = []
    stage_totals: Counter[str] = Counter()
    detections: list[list[Detection]] = []
    for image in timed:
        started = time.perf_counter()
        found = detector.detect(image)
        latencies.append((time.perf_counter() - started) * 1000)
        stage_totals.update(detector.last_speed_ms)
        detections.append(found)

    return RunResult(
        model=model,
        latencies_ms=latencies,
        stage_ms={stage: total / len(timed) for stage, total in stage_totals.items()},
        input_shape=detector.input_shape(timed[0]),
        detections=detections,
    )


def report_speed(result: RunResult) -> None:
    latencies = np.array(result.latencies_ms)
    mean = float(latencies.mean())
    classes = Counter(d.class_name for frame in result.detections for d in frame)
    logger.info(
        "%s: input %s | latency mean %.1f ms, median %.1f, p95 %.1f, min %.1f, max %.1f"
        " | %.1f FPS",
        result.model,
        result.input_shape,
        mean,
        float(np.median(latencies)),
        float(np.percentile(latencies, 95)),
        float(latencies.min()),
        float(latencies.max()),
        1000 / mean,
    )
    logger.info(
        "%s: stages (ms) %s | detections %d %s",
        result.model,
        {stage: round(ms, 1) for stage, ms in result.stage_ms.items()},
        sum(classes.values()),
        dict(classes),
    )


def report_agreement(reference: RunResult, other: RunResult, iou_threshold: float) -> None:
    matched = ref_total = other_total = 0
    iou_sum = 0.0
    for ref_frame, other_frame in zip(reference.detections, other.detections, strict=True):
        match = match_detections(ref_frame, other_frame, iou_threshold)
        matched += match.matched
        ref_total += match.reference_total
        other_total += match.other_total
        iou_sum += match.iou_sum
    logger.info(
        "%s vs %s at IoU >= %.2f: %d matched | %.1f%% of reference boxes found,"
        " %.1f%% of its boxes confirmed | mean matched IoU %.3f",
        other.model,
        reference.model,
        iou_threshold,
        matched,
        100 * matched / ref_total if ref_total else 100.0,
        100 * matched / other_total if other_total else 100.0,
        iou_sum / matched if matched else 0.0,
    )


def main() -> None:
    import torch

    config = load_config(parse_args().config)
    bench = config.benchmark
    needed = bench.warmup + bench.frames
    frames = [
        frame.image
        for frame in read_frames(
            config.video.path, config.video.stride, config.video.resize_width, needed
        )
    ]
    if len(frames) <= bench.warmup:
        raise ValueError(f"Video gave {len(frames)} frames, need more than {bench.warmup}")
    logger.info(
        "Loaded %d frames of %s (%.0f MB in RAM) | CPU cores %s, torch threads %d",
        len(frames),
        frames[0].shape,
        sum(f.nbytes for f in frames) / 1e6,
        os.cpu_count(),
        torch.get_num_threads(),
    )

    results: list[RunResult] = []
    for model in bench.models:
        results.append(run_model(model, config.detection, bench, frames))
        gc.collect()

    for result in results:
        report_speed(result)
    reference = results[0]
    for other in results[1:]:
        report_agreement(reference, other, bench.match_iou)
        logger.info(
            "Speed-up of %s over %s: %.2fx",
            other.model,
            reference.model,
            float(np.mean(reference.latencies_ms)) / float(np.mean(other.latencies_ms)),
        )


if __name__ == "__main__":
    main()
