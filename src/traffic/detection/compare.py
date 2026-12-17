"""Compare two sets of detections of the same frame, e.g. from two backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from traffic.detection.detector import Detection

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class MatchResult:
    matched: int
    reference_total: int
    other_total: int
    iou_sum: float


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes, in [0, 1]."""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    intersection = inter_w * inter_h
    union = _area(a) + _area(b) - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(
    reference: Sequence[Detection],
    other: Sequence[Detection],
    iou_threshold: float,
) -> MatchResult:
    """Greedily pair same-class boxes, highest IoU first; each box pairs at most once."""
    pairs = sorted(
        (
            (score, ref_index, other_index)
            for ref_index, ref in enumerate(reference)
            for other_index, candidate in enumerate(other)
            if ref.class_id == candidate.class_id
            and (score := iou(ref.xyxy, candidate.xyxy)) >= iou_threshold
        ),
        reverse=True,
    )

    used_ref: set[int] = set()
    used_other: set[int] = set()
    iou_sum = 0.0
    for score, ref_index, other_index in pairs:
        if ref_index in used_ref or other_index in used_other:
            continue
        used_ref.add(ref_index)
        used_other.add(other_index)
        iou_sum += score

    return MatchResult(
        matched=len(used_ref),
        reference_total=len(reference),
        other_total=len(other),
        iou_sum=iou_sum,
    )


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
