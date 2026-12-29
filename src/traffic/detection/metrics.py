"""Pure-Python object detection evaluation metrics (AP, mAP, confusion matrix).

Uses COCO-style 101-point precision-recall interpolation across IoU thresholds
0.50..0.95 and runs without loading any ML model or video file.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from traffic.detection.compare import Box, iou

COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.50 + 0.05 * step, 2) for step in range(10)
)
_RECALL_POINTS = np.linspace(0.0, 1.0, 101)
BACKGROUND_LABEL = "background"
FAILURE_MISS = "miss"
FAILURE_CLASS_MISMATCH = "class_mismatch"
FAILURE_FALSE_POSITIVE = "false_positive"
FAILURE_LOCALIZATION = "localization"
_FAILURE_TIER: dict[str, int] = {
    FAILURE_MISS: 3,
    FAILURE_CLASS_MISMATCH: 3,
    FAILURE_FALSE_POSITIVE: 2,
    FAILURE_LOCALIZATION: 1,
}


@dataclass(frozen=True)
class GroundTruthBox:
    xyxy: Box
    class_id: int
    class_name: str


@dataclass(frozen=True)
class PredictedBox:
    xyxy: Box
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True)
class ImageEvalSample:
    image_id: str
    lighting: str
    ground_truth: tuple[GroundTruthBox, ...]
    predictions: tuple[PredictedBox, ...]


@dataclass(frozen=True)
class ClassMetrics:
    class_id: int
    class_name: str
    ground_truth_count: int
    prediction_count: int
    ap50: float
    ap50_95: float
    precision_at_conf: float
    recall_at_conf: float
    tp_at_conf: int
    fp_at_conf: int
    fn_at_conf: int


@dataclass(frozen=True)
class LightingMetrics:
    lighting: str
    num_images: int
    ground_truth_boxes: int
    map50: float
    map50_95: float
    map50_known_classes: float | None
    per_class_ap50: dict[str, float]


@dataclass(frozen=True)
class DetectionFailure:
    image_id: str
    lighting: str
    failure_type: str
    class_name: str
    score: float
    gt_xyxy: Box | None
    pred_xyxy: Box | None
    pred_confidence: float | None
    pred_class_name: str | None
    iou: float | None


@dataclass(frozen=True)
class EvaluationSummary:
    num_images: int
    classes: tuple[ClassMetrics, ...]
    map50_all_classes: float
    map50_95_all_classes: float
    map50_present_classes: float
    map50_95_present_classes: float
    map50_known_classes: float | None
    map50_95_known_classes: float | None
    known_class_names: tuple[str, ...]
    operating_confidence: float
    iou_threshold: float
    confusion_matrix: dict[str, dict[str, int]]
    by_lighting: dict[str, LightingMetrics]


def yolo_to_xyxy(
    cx: float,
    cy: float,
    w: float,
    h: float,
    image_width: int,
    image_height: int,
) -> Box:
    """Convert normalized YOLO [cx, cy, w, h] coordinates to clamped pixel xyxy."""
    if image_width < 1 or image_height < 1:
        raise ValueError(
            f"Image dimensions must be >= 1, got {image_width}x{image_height}"
        )
    if not all(math.isfinite(val) for val in (cx, cy, w, h)):
        raise ValueError(f"YOLO box values must be finite, got {(cx, cy, w, h)!r}")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"YOLO box width and height must be > 0, got w={w}, h={h}")

    x1 = max(0.0, min(float(image_width), (cx - w / 2.0) * image_width))
    y1 = max(0.0, min(float(image_height), (cy - h / 2.0) * image_height))
    x2 = max(0.0, min(float(image_width), (cx + w / 2.0) * image_width))
    y2 = max(0.0, min(float(image_height), (cy + h / 2.0) * image_height))
    return (x1, y1, x2, y2)


def load_yolo_labels(
    label_path: Path,
    image_width: int,
    image_height: int,
    class_names: Sequence[str],
) -> list[GroundTruthBox]:
    """Parse a YOLO `.txt` annotation file into pixel-space GroundTruthBox items."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    boxes: list[GroundTruthBox] = []
    text = label_path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(
                f"{label_path}:{line_no} expected at least 5 values, got {len(parts)}"
            )
        try:
            class_id = int(parts[0])
            cx, cy, w, h = (float(parts[idx]) for idx in range(1, 5))
        except ValueError as exc:
            raise ValueError(
                f"{label_path}:{line_no} invalid numeric value: {line!r}"
            ) from exc

        if not 0 <= class_id < len(class_names):
            raise ValueError(
                f"{label_path}:{line_no} class_id {class_id} out of range "
                f"[0, {len(class_names) - 1}]"
            )
        boxes.append(
            GroundTruthBox(
                xyxy=yolo_to_xyxy(cx, cy, w, h, image_width, image_height),
                class_id=class_id,
                class_name=class_names[class_id],
            )
        )
    return boxes


def compute_ap(recalls: Sequence[float], precisions: Sequence[float]) -> float:
    """Compute COCO-style 101-point interpolated Average Precision in [0, 1]."""
    if not recalls or not precisions:
        return 0.0
    if len(recalls) != len(precisions):
        raise ValueError("recalls and precisions must have the same length")

    rec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    prec = np.concatenate(([0.0], np.asarray(precisions, dtype=np.float64), [0.0]))

    # Precision envelope: monotonically non-increasing from right to left.
    for idx in range(len(prec) - 2, -1, -1):
        prec[idx] = max(prec[idx], prec[idx + 1])

    # Step-wise right-continuous lookup matching pycocotools / Ultralytics 101-pt AP.
    indices = np.searchsorted(rec, _RECALL_POINTS, side="left")
    indices = np.clip(indices, 0, len(prec) - 1)
    sampled = prec[indices]
    return float(np.mean(sampled))


def evaluate_dataset(
    samples: Sequence[ImageEvalSample],
    class_names: Sequence[str],
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    operating_confidence: float = 0.25,
    primary_iou: float = 0.50,
    known_class_names: Sequence[str] | None = None,
) -> EvaluationSummary:
    """Evaluate predictions vs ground truth across classes, IoUs, and lighting tags."""
    if not class_names:
        raise ValueError("class_names must be non-empty")
    if not iou_thresholds:
        raise ValueError("iou_thresholds must be non-empty")

    known_tuple = (
        tuple(known_class_names) if known_class_names is not None else tuple(class_names)
    )
    known_set = set(known_tuple)

    class_metrics = tuple(
        _evaluate_class(
            samples=samples,
            class_id=class_id,
            class_name=class_name,
            iou_thresholds=iou_thresholds,
            primary_iou=primary_iou,
            operating_confidence=operating_confidence,
        )
        for class_id, class_name in enumerate(class_names)
    )

    map50_all = _mean([cm.ap50 for cm in class_metrics])
    map50_95_all = _mean([cm.ap50_95 for cm in class_metrics])

    present = [cm for cm in class_metrics if cm.ground_truth_count > 0]
    map50_present = _mean([cm.ap50 for cm in present])
    map50_95_present = _mean([cm.ap50_95 for cm in present])

    known_present = [
        cm
        for cm in class_metrics
        if cm.class_name in known_set and cm.ground_truth_count > 0
    ]
    map50_known = _mean([cm.ap50 for cm in known_present]) if known_present else None
    map50_95_known = (
        _mean([cm.ap50_95 for cm in known_present]) if known_present else None
    )

    confusion = _build_confusion_matrix(
        samples=samples,
        class_names=class_names,
        iou_threshold=primary_iou,
        operating_confidence=operating_confidence,
    )

    by_lighting = _evaluate_by_lighting(
        samples=samples,
        class_names=class_names,
        iou_thresholds=iou_thresholds,
        primary_iou=primary_iou,
        operating_confidence=operating_confidence,
        known_set=known_set,
    )

    return EvaluationSummary(
        num_images=len(samples),
        classes=class_metrics,
        map50_all_classes=map50_all,
        map50_95_all_classes=map50_95_all,
        map50_present_classes=map50_present,
        map50_95_present_classes=map50_95_present,
        map50_known_classes=map50_known,
        map50_95_known_classes=map50_95_known,
        known_class_names=known_tuple,
        operating_confidence=operating_confidence,
        iou_threshold=primary_iou,
        confusion_matrix=confusion,
        by_lighting=by_lighting,
    )


def _evaluate_class(
    samples: Sequence[ImageEvalSample],
    class_id: int,
    class_name: str,
    iou_thresholds: Sequence[float],
    primary_iou: float,
    operating_confidence: float,
) -> ClassMetrics:
    gt_by_image: dict[str, list[GroundTruthBox]] = {}
    total_gt = 0
    preds: list[tuple[float, str, PredictedBox]] = []

    for sample in samples:
        gt_boxes = [box for box in sample.ground_truth if box.class_id == class_id]
        if gt_boxes:
            gt_by_image[sample.image_id] = gt_boxes
            total_gt += len(gt_boxes)
        for pred in sample.predictions:
            if pred.class_id == class_id:
                preds.append((pred.confidence, sample.image_id, pred))

    preds.sort(key=lambda item: item[0], reverse=True)

    ap_by_iou: dict[float, float] = {}
    for thr in iou_thresholds:
        ap_by_iou[thr] = _class_ap_at_iou(gt_by_image, preds, total_gt, thr)

    ap50 = (
        ap_by_iou[primary_iou]
        if primary_iou in ap_by_iou
        else _class_ap_at_iou(gt_by_image, preds, total_gt, primary_iou)
    )
    ap50_95 = _mean(list(ap_by_iou.values()))

    op_preds = [item for item in preds if item[0] >= operating_confidence]
    tp, fp, fn = _operating_counts(gt_by_image, op_preds, total_gt, primary_iou)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return ClassMetrics(
        class_id=class_id,
        class_name=class_name,
        ground_truth_count=total_gt,
        prediction_count=len(op_preds),
        ap50=ap50,
        ap50_95=ap50_95,
        precision_at_conf=precision,
        recall_at_conf=recall,
        tp_at_conf=tp,
        fp_at_conf=fp,
        fn_at_conf=fn,
    )


def _class_ap_at_iou(
    gt_by_image: Mapping[str, Sequence[GroundTruthBox]],
    sorted_preds: Sequence[tuple[float, str, PredictedBox]],
    total_gt: int,
    iou_threshold: float,
) -> float:
    if total_gt == 0 or not sorted_preds:
        return 0.0

    matched: dict[str, set[int]] = {img_id: set() for img_id in gt_by_image}
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    for _, image_id, pred in sorted_preds:
        gt_boxes = gt_by_image.get(image_id)
        if not gt_boxes:
            tp_flags.append(0)
            fp_flags.append(1)
            continue

        best_iou = 0.0
        best_idx = -1
        used = matched[image_id]
        for idx, gt in enumerate(gt_boxes):
            if idx in used:
                continue
            score = iou(pred.xyxy, gt.xyxy)
            if score >= iou_threshold and score > best_iou:
                best_iou = score
                best_idx = idx

        if best_idx >= 0:
            used.add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    cum_tp = np.cumsum(tp_flags, dtype=np.float64)
    cum_fp = np.cumsum(fp_flags, dtype=np.float64)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    return compute_ap(recalls.tolist(), precisions.tolist())


def _operating_counts(
    gt_by_image: Mapping[str, Sequence[GroundTruthBox]],
    sorted_preds: Sequence[tuple[float, str, PredictedBox]],
    total_gt: int,
    iou_threshold: float,
) -> tuple[int, int, int]:
    matched: dict[str, set[int]] = {img_id: set() for img_id in gt_by_image}
    tp = 0
    fp = 0
    for _, image_id, pred in sorted_preds:
        gt_boxes = gt_by_image.get(image_id)
        if not gt_boxes:
            fp += 1
            continue
        used = matched[image_id]
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if idx in used:
                continue
            score = iou(pred.xyxy, gt.xyxy)
            if score >= iou_threshold and score > best_iou:
                best_iou = score
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            tp += 1
        else:
            fp += 1
    fn = total_gt - tp
    return tp, fp, fn


def _build_confusion_matrix(
    samples: Sequence[ImageEvalSample],
    class_names: Sequence[str],
    iou_threshold: float,
    operating_confidence: float,
) -> dict[str, dict[str, int]]:
    """Build GT-row x Predicted-col confusion counts at operating confidence."""
    labels = [*class_names, BACKGROUND_LABEL]
    matrix: dict[str, dict[str, int]] = {
        gt_label: {pred_label: 0 for pred_label in labels} for gt_label in labels
    }

    for sample in samples:
        gts = sample.ground_truth
        preds = [p for p in sample.predictions if p.confidence >= operating_confidence]
        pairs = sorted(
            (
                (score, gt_idx, pred_idx)
                for gt_idx, gt in enumerate(gts)
                for pred_idx, pred in enumerate(preds)
                if (score := iou(gt.xyxy, pred.xyxy)) >= iou_threshold
            ),
            reverse=True,
        )
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        for _, gt_idx, pred_idx in pairs:
            if gt_idx in matched_gt or pred_idx in matched_pred:
                continue
            matched_gt.add(gt_idx)
            matched_pred.add(pred_idx)
            matrix[gts[gt_idx].class_name][preds[pred_idx].class_name] += 1

        for gt_idx, gt in enumerate(gts):
            if gt_idx not in matched_gt:
                matrix[gt.class_name][BACKGROUND_LABEL] += 1
        for pred_idx, pred in enumerate(preds):
            if pred_idx not in matched_pred:
                matrix[BACKGROUND_LABEL][pred.class_name] += 1

    return matrix


def _evaluate_by_lighting(
    samples: Sequence[ImageEvalSample],
    class_names: Sequence[str],
    iou_thresholds: Sequence[float],
    primary_iou: float,
    operating_confidence: float,
    known_set: set[str],
) -> dict[str, LightingMetrics]:
    grouped: dict[str, list[ImageEvalSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.lighting, []).append(sample)

    results: dict[str, LightingMetrics] = {}
    for lighting, subset in sorted(grouped.items()):
        metrics = [
            _evaluate_class(
                samples=subset,
                class_id=cid,
                class_name=cname,
                iou_thresholds=iou_thresholds,
                primary_iou=primary_iou,
                operating_confidence=operating_confidence,
            )
            for cid, cname in enumerate(class_names)
        ]
        present = [cm for cm in metrics if cm.ground_truth_count > 0]
        known_present = [cm for cm in present if cm.class_name in known_set]
        results[lighting] = LightingMetrics(
            lighting=lighting,
            num_images=len(subset),
            ground_truth_boxes=sum(cm.ground_truth_count for cm in metrics),
            map50=_mean([cm.ap50 for cm in present]),
            map50_95=_mean([cm.ap50_95 for cm in present]),
            map50_known_classes=(
                _mean([cm.ap50 for cm in known_present]) if known_present else None
            ),
            per_class_ap50={cm.class_name: cm.ap50 for cm in metrics},
        )
    return results


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def collect_failures(
    samples: Sequence[ImageEvalSample],
    operating_confidence: float = 0.25,
    iou_threshold: float = 0.50,
    localization_iou_min: float = 0.10,
) -> list[DetectionFailure]:
    """Collect operating-point misses, class mismatches, FPs, and weak localization."""
    failures: list[DetectionFailure] = []
    for sample in samples:
        failures.extend(
            _image_failures(
                sample=sample,
                operating_confidence=operating_confidence,
                iou_threshold=iou_threshold,
                localization_iou_min=localization_iou_min,
            )
        )
    return failures


def rank_failures(
    failures: Sequence[DetectionFailure],
    rare_classes: Sequence[str] = (),
    max_failures: int = 50,
) -> list[DetectionFailure]:
    """Rank misses/mismatches first, then confident FPs, then weak localization."""
    if max_failures < 1:
        raise ValueError(f"max_failures must be >= 1, got {max_failures}")
    rare = set(rare_classes)

    def sort_key(failure: DetectionFailure) -> tuple[int, float, int, str, str]:
        return (
            -_FAILURE_TIER[failure.failure_type],
            -failure.score,
            0 if failure.class_name in rare else 1,
            failure.image_id,
            failure.failure_type,
        )

    return sorted(failures, key=sort_key)[:max_failures]


def failure_counts(failures: Sequence[DetectionFailure]) -> dict[str, int]:
    counts = {
        FAILURE_MISS: 0,
        FAILURE_CLASS_MISMATCH: 0,
        FAILURE_FALSE_POSITIVE: 0,
        FAILURE_LOCALIZATION: 0,
    }
    for failure in failures:
        counts[failure.failure_type] = counts.get(failure.failure_type, 0) + 1
    return counts


def failure_to_dict(failure: DetectionFailure) -> dict[str, Any]:
    return {
        "image_id": failure.image_id,
        "lighting": failure.lighting,
        "failure_type": failure.failure_type,
        "class_name": failure.class_name,
        "score": round(failure.score, 4),
        "gt_xyxy": list(failure.gt_xyxy) if failure.gt_xyxy is not None else None,
        "pred_xyxy": list(failure.pred_xyxy) if failure.pred_xyxy is not None else None,
        "pred_confidence": (
            round(failure.pred_confidence, 4)
            if failure.pred_confidence is not None
            else None
        ),
        "pred_class_name": failure.pred_class_name,
        "iou": round(failure.iou, 4) if failure.iou is not None else None,
    }


def _image_failures(
    sample: ImageEvalSample,
    operating_confidence: float,
    iou_threshold: float,
    localization_iou_min: float,
) -> list[DetectionFailure]:
    gts = sample.ground_truth
    preds = [
        pred
        for pred in sample.predictions
        if pred.confidence >= operating_confidence
    ]
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    same_class_pairs = sorted(
        (
            (score, gt_idx, pred_idx)
            for gt_idx, gt in enumerate(gts)
            for pred_idx, pred in enumerate(preds)
            if pred.class_id == gt.class_id
            and (score := iou(gt.xyxy, pred.xyxy)) >= iou_threshold
        ),
        reverse=True,
    )
    for _, gt_idx, pred_idx in same_class_pairs:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)

    failures: list[DetectionFailure] = []
    for gt_idx, gt in enumerate(gts):
        if gt_idx in matched_gt:
            continue
        best_wrong_iou = 0.0
        best_wrong_idx = -1
        best_same_iou = 0.0
        best_same_idx = -1
        for pred_idx, pred in enumerate(preds):
            if pred_idx in matched_pred:
                continue
            score = iou(gt.xyxy, pred.xyxy)
            if pred.class_id == gt.class_id:
                if score > best_same_iou:
                    best_same_iou = score
                    best_same_idx = pred_idx
            elif score >= iou_threshold and score > best_wrong_iou:
                best_wrong_iou = score
                best_wrong_idx = pred_idx

        if best_wrong_idx >= 0:
            pred = preds[best_wrong_idx]
            matched_pred.add(best_wrong_idx)
            failures.append(
                DetectionFailure(
                    image_id=sample.image_id,
                    lighting=sample.lighting,
                    failure_type=FAILURE_CLASS_MISMATCH,
                    class_name=gt.class_name,
                    score=best_wrong_iou,
                    gt_xyxy=gt.xyxy,
                    pred_xyxy=pred.xyxy,
                    pred_confidence=pred.confidence,
                    pred_class_name=pred.class_name,
                    iou=best_wrong_iou,
                )
            )
        elif best_same_idx >= 0 and best_same_iou >= localization_iou_min:
            pred = preds[best_same_idx]
            matched_pred.add(best_same_idx)
            failures.append(
                DetectionFailure(
                    image_id=sample.image_id,
                    lighting=sample.lighting,
                    failure_type=FAILURE_LOCALIZATION,
                    class_name=gt.class_name,
                    score=1.0 - best_same_iou,
                    gt_xyxy=gt.xyxy,
                    pred_xyxy=pred.xyxy,
                    pred_confidence=pred.confidence,
                    pred_class_name=pred.class_name,
                    iou=best_same_iou,
                )
            )
        else:
            failures.append(
                DetectionFailure(
                    image_id=sample.image_id,
                    lighting=sample.lighting,
                    failure_type=FAILURE_MISS,
                    class_name=gt.class_name,
                    score=_box_area(gt.xyxy),
                    gt_xyxy=gt.xyxy,
                    pred_xyxy=None,
                    pred_confidence=None,
                    pred_class_name=None,
                    iou=best_same_iou if best_same_iou > 0.0 else None,
                )
            )

    for pred_idx, pred in enumerate(preds):
        if pred_idx in matched_pred:
            continue
        failures.append(
            DetectionFailure(
                image_id=sample.image_id,
                lighting=sample.lighting,
                failure_type=FAILURE_FALSE_POSITIVE,
                class_name=pred.class_name,
                score=pred.confidence,
                gt_xyxy=None,
                pred_xyxy=pred.xyxy,
                pred_confidence=pred.confidence,
                pred_class_name=pred.class_name,
                iou=None,
            )
        )
    return failures


def summary_to_dict(
    summary: EvaluationSummary, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """Convert EvaluationSummary into a JSON-serializable dictionary."""
    return {
        "metadata": dict(metadata),
        "num_images": summary.num_images,
        "operating_confidence": summary.operating_confidence,
        "iou_threshold": summary.iou_threshold,
        "known_classes": list(summary.known_class_names),
        "overall": {
            "map50_all_classes": round(summary.map50_all_classes, 4),
            "map50_95_all_classes": round(summary.map50_95_all_classes, 4),
            "map50_present_classes": round(summary.map50_present_classes, 4),
            "map50_95_present_classes": round(summary.map50_95_present_classes, 4),
            "map50_known_classes": (
                round(summary.map50_known_classes, 4)
                if summary.map50_known_classes is not None
                else None
            ),
            "map50_95_known_classes": (
                round(summary.map50_95_known_classes, 4)
                if summary.map50_95_known_classes is not None
                else None
            ),
        },
        "per_class": [
            {
                "class_id": cm.class_id,
                "class_name": cm.class_name,
                "gt_count": cm.ground_truth_count,
                "pred_count": cm.prediction_count,
                "ap50": round(cm.ap50, 4),
                "ap50_95": round(cm.ap50_95, 4),
                "precision": round(cm.precision_at_conf, 4),
                "recall": round(cm.recall_at_conf, 4),
                "tp": cm.tp_at_conf,
                "fp": cm.fp_at_conf,
                "fn": cm.fn_at_conf,
            }
            for cm in summary.classes
        ],
        "by_lighting": {
            lighting: {
                "num_images": lm.num_images,
                "gt_boxes": lm.ground_truth_boxes,
                "map50": round(lm.map50, 4),
                "map50_95": round(lm.map50_95, 4),
                "map50_known_classes": (
                    round(lm.map50_known_classes, 4)
                    if lm.map50_known_classes is not None
                    else None
                ),
                "per_class_ap50": {
                    k: round(v, 4) for k, v in lm.per_class_ap50.items()
                },
            }
            for lighting, lm in summary.by_lighting.items()
        },
        "confusion_matrix": summary.confusion_matrix,
    }


def format_markdown_report(
    summary: EvaluationSummary,
    title: str,
    metadata: Mapping[str, Any],
) -> str:
    """Format an EvaluationSummary as a human-readable Markdown report."""
    lines = [f"# {title}", ""]
    for key, value in metadata.items():
        lines.append(f"- **{key}:** `{value}`")
    lines.extend(
        [
            f"- **Images evaluated:** {summary.num_images}",
            f"- **Known model classes:** {', '.join(summary.known_class_names)}",
            f"- **mAP@0.50 (present classes):** {summary.map50_present_classes:.4f}",
            f"- **mAP@0.50:0.95 (present classes):** {summary.map50_95_present_classes:.4f}",
        ]
    )
    if summary.map50_known_classes is not None:
        lines.append(
            f"- **mAP@0.50 (known classes only):** {summary.map50_known_classes:.4f}"
        )
    if summary.map50_95_known_classes is not None:
        lines.append(
            f"- **mAP@0.50:0.95 (known classes only):** {summary.map50_95_known_classes:.4f}"
        )

    lines.extend(
        [
            "",
            "## Per-Class Results",
            "",
            "| Class | GT | Preds (@conf) | AP@0.50 | AP@0.50:0.95 | P (@conf) | R (@conf) | TP | FP | FN |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cm in summary.classes:
        lines.append(
            f"| {cm.class_name} | {cm.ground_truth_count} | {cm.prediction_count} "
            f"| {cm.ap50:.4f} | {cm.ap50_95:.4f} | {cm.precision_at_conf:.4f} "
            f"| {cm.recall_at_conf:.4f} | {cm.tp_at_conf} | {cm.fp_at_conf} "
            f"| {cm.fn_at_conf} |"
        )

    if summary.by_lighting:
        lines.extend(
            [
                "",
                "## Day vs Night Breakdown",
                "",
                "| Lighting | Images | GT Boxes | mAP@0.50 | mAP@0.50:0.95 | mAP@0.50 (known) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for lighting, lm in summary.by_lighting.items():
            known_str = (
                f"{lm.map50_known_classes:.4f}"
                if lm.map50_known_classes is not None
                else "n/a"
            )
            lines.append(
                f"| {lighting} | {lm.num_images} | {lm.ground_truth_boxes} "
                f"| {lm.map50:.4f} | {lm.map50_95:.4f} | {known_str} |"
            )

    lines.append("")
    return "\n".join(lines)
