"""Collect frames from several streams and split one batched result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traffic.detection.detector import Detection

PARTIAL_BATCH_MODES = frozenset({"run", "pad", "hold"})


@dataclass(frozen=True)
class StreamImage:
    """One image tagged with the camera stream it came from."""

    stream_id: str
    image: object


def check_partial_batch_mode(mode: str) -> str:
    if mode not in PARTIAL_BATCH_MODES:
        raise ValueError(
            f"partial_batch must be one of {sorted(PARTIAL_BATCH_MODES)}, got {mode!r}"
        )
    return mode


def collect_cross_stream_batch(
    frames_by_stream: Mapping[str, object],
    stream_order: Sequence[str],
    max_batch: int,
) -> list[StreamImage]:
    """Take at most one waiting frame from each stream, up to `max_batch`."""
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1, got {max_batch}")
    batch: list[StreamImage] = []
    for stream_id in stream_order:
        if stream_id not in frames_by_stream:
            continue
        batch.append(StreamImage(stream_id, frames_by_stream[stream_id]))
        if len(batch) >= max_batch:
            break
    return batch


def should_run_batch(
    collected: int, max_batch: int, mode: str, *, timed_out: bool
) -> bool:
    """Decide whether a partial cross-stream batch should run now."""
    check_partial_batch_mode(mode)
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1, got {max_batch}")
    if collected < 0:
        raise ValueError(f"collected must be >= 0, got {collected}")
    if collected == 0:
        return False
    if collected >= max_batch:
        return True
    return mode != "hold" or timed_out


def prepare_inference_batch(
    images: Sequence[object], max_batch: int, mode: str
) -> tuple[list[object], int]:
    """Return images to send to the model and how many of them are real.

    `pad` repeats the last image so a static engine always sees `max_batch`.
    `run` and `hold` send the collected images unchanged.
    """
    check_partial_batch_mode(mode)
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1, got {max_batch}")
    if not images:
        raise ValueError("Cannot prepare an empty batch")
    if len(images) > max_batch:
        raise ValueError(
            f"batch has {len(images)} images, max_batch is {max_batch}"
        )
    real_count = len(images)
    prepared = list(images)
    if mode == "pad" and real_count < max_batch:
        prepared.extend([images[-1]] * (max_batch - real_count))
    return prepared, real_count


def split_batch_detections(
    stream_ids: Sequence[str],
    detections: Sequence[Sequence[Detection]],
) -> list[tuple[str, list[Detection]]]:
    """Give each stream the detections from its own image in the batch."""
    if len(stream_ids) != len(detections):
        raise ValueError(
            f"stream count {len(stream_ids)} does not match "
            f"detection lists {len(detections)}"
        )
    return [
        (stream_id, list(frame_detections))
        for stream_id, frame_detections in zip(stream_ids, detections, strict=True)
    ]
