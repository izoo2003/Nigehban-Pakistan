"""Rank the worst Phase 3 test-set failures and save GT-vs-pred overlays."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_detector import (
    collect_entries,
    discover_supported_classes,
    load_eval_config,
)

from traffic.detection.detector import Detector
from traffic.detection.draw import draw_eval_overlay
from traffic.detection.metrics import (
    ImageEvalSample,
    PredictedBox,
    collect_failures,
    failure_counts,
    failure_to_dict,
    load_yolo_labels,
    rank_failures,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    parser.add_argument("--weights", default=None, type=Path)
    parser.add_argument("--max-failures", default=None, type=int)
    return parser.parse_args()


def _caption(rank: int, failure_type: str, class_name: str, lighting: str) -> str:
    return f"#{rank} {failure_type} {class_name} ({lighting})"


def main() -> None:
    args = parse_args()
    canonical_classes, cfg, _title = load_eval_config(args.config, "eval")
    canonical_id_by_name = {name: idx for idx, name in enumerate(canonical_classes)}

    weights = args.weights or Path(cfg["weights"])
    images_dir = Path(cfg["images_dir"])
    labels_dir = Path(cfg["labels_dir"])
    manifest_path = Path(cfg["manifest_csv"]) if cfg.get("manifest_csv") else None
    failures_dir = Path(cfg["failures_dir"])
    failures_json = Path(cfg["failures_json"])
    max_failures = int(args.max_failures or cfg.get("max_failures", 50))
    rare_classes = [str(name) for name in cfg.get("rare_classes", [])]

    imgsz = int(cfg.get("imgsz", 640))
    device = str(cfg.get("device", "cpu"))
    eval_conf = float(cfg.get("eval_confidence", 0.001))
    operating_conf = float(cfg.get("operating_confidence", 0.25))
    iou_thr = float(cfg.get("iou_threshold", 0.50))
    loc_iou_min = float(cfg.get("localization_iou_min", 0.10))

    entries = collect_entries(images_dir, labels_dir, manifest_path)
    supported_classes = discover_supported_classes(weights, canonical_classes)
    detector = Detector(weights, supported_classes, eval_conf, imgsz, device)

    samples: list[ImageEvalSample] = []
    images_by_id: dict[str, Any] = {}
    for entry in entries:
        image = cv2.imread(str(entry.image_path))
        if image is None:
            raise OSError(f"OpenCV failed to read image: {entry.image_path}")
        height, width = image.shape[:2]
        gt_boxes = load_yolo_labels(entry.label_path, width, height, canonical_classes)
        detections = detector.detect(image)
        preds = tuple(
            PredictedBox(
                xyxy=det.xyxy,
                confidence=det.confidence,
                class_id=canonical_id_by_name[det.class_name],
                class_name=det.class_name,
            )
            for det in detections
            if det.class_name in canonical_id_by_name
        )
        samples.append(
            ImageEvalSample(
                image_id=entry.image_id,
                lighting=entry.lighting,
                ground_truth=tuple(gt_boxes),
                predictions=preds,
            )
        )
        images_by_id[entry.image_id] = image

    all_failures = collect_failures(
        samples,
        operating_confidence=operating_conf,
        iou_threshold=iou_thr,
        localization_iou_min=loc_iou_min,
    )
    ranked = rank_failures(
        all_failures, rare_classes=rare_classes, max_failures=max_failures
    )
    counts = failure_counts(all_failures)

    failures_dir.mkdir(parents=True, exist_ok=True)
    overlay_paths: list[str] = []
    samples_by_id = {sample.image_id: sample for sample in samples}
    for rank, failure in enumerate(ranked, start=1):
        sample = samples_by_id[failure.image_id]
        overlay = draw_eval_overlay(
            images_by_id[failure.image_id],
            ground_truth=[(box.xyxy, box.class_name) for box in sample.ground_truth],
            predictions=[
                (pred.xyxy, pred.class_name, pred.confidence)
                for pred in sample.predictions
                if pred.confidence >= operating_conf
            ],
            highlight_gt=failure.gt_xyxy,
            highlight_pred=failure.pred_xyxy,
            caption=_caption(
                rank, failure.failure_type, failure.class_name, failure.lighting
            ),
        )
        filename = (
            f"{rank:02d}_{failure.failure_type}_{failure.class_name}_{failure.image_id}.jpg"
        )
        overlay_path = failures_dir / filename
        if not cv2.imwrite(str(overlay_path), overlay):
            raise OSError(f"Failed to write overlay: {overlay_path}")
        overlay_paths.append(str(overlay_path))

    payload = {
        "weights": str(weights),
        "operating_confidence": operating_conf,
        "iou_threshold": iou_thr,
        "localization_iou_min": loc_iou_min,
        "num_images": len(samples),
        "total_failures": len(all_failures),
        "counts": counts,
        "ranked": [
            {**failure_to_dict(failure), "rank": rank, "overlay": overlay_paths[rank - 1]}
            for rank, failure in enumerate(ranked, start=1)
        ],
    }
    failures_json.parent.mkdir(parents=True, exist_ok=True)
    failures_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Collected %d operating-point failures on %d images: miss=%d mismatch=%d fp=%d loc=%d",
        len(all_failures),
        len(samples),
        counts["miss"],
        counts["class_mismatch"],
        counts["false_positive"],
        counts["localization"],
    )
    logger.info("Saved top %d overlays -> %s", len(ranked), failures_dir)
    logger.info("Saved failure list -> %s", failures_json)


if __name__ == "__main__":
    main()
