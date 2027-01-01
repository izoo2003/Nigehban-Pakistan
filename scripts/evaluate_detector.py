"""Evaluate a YOLO model (pretrained baseline or fine-tuned) on a YOLO-labelled test set."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.detection.detector import Detector
from traffic.detection.metrics import (
    ImageEvalSample,
    PredictedBox,
    evaluate_dataset,
    format_markdown_report,
    load_yolo_labels,
    summary_to_dict,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class EvalImageEntry:
    image_id: str
    image_path: Path
    label_path: Path
    lighting: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    parser.add_argument("--weights", default=None, type=Path)
    parser.add_argument("--images-dir", default=None, type=Path)
    parser.add_argument("--labels-dir", default=None, type=Path)
    parser.add_argument("--manifest", default=None, type=Path)
    parser.add_argument("--report-json", default=None, type=Path)
    parser.add_argument("--report-md", default=None, type=Path)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--section",
        default=None,
        choices=("eval", "baseline"),
        help="Config section to read. Defaults to eval when that block exists.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override the config device, for example 0 on a Colab GPU.",
    )
    return parser.parse_args()


def load_eval_config(
    path: Path, section: str | None = None
) -> tuple[list[str], dict[str, Any], str]:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    classes = [str(c) for c in raw.get("classes", [])]
    if not classes:
        raise ValueError(f"No classes defined in {path}")
    if section is None:
        section = "eval" if isinstance(raw.get("eval"), dict) else "baseline"
    cfg = raw.get(section, {})
    if not isinstance(cfg, dict) or not cfg:
        raise TypeError(f"Expected '{section}' mapping in {path}")
    default_title = (
        "Phase 3 Fine-tuned Evaluation Report"
        if section == "eval"
        else "Phase 3 Baseline Evaluation Report"
    )
    title = str(cfg.get("report_title") or default_title)
    return classes, cfg, title


def collect_entries(
    images_dir: Path, labels_dir: Path, manifest_path: Path | None
) -> list[EvalImageEntry]:
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Images folder not found: {images_dir}. "
            "Run `python scripts/extract_frames.py --split test_set` first."
        )
    if not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Labels folder not found: {labels_dir}. "
            "Export CVAT YOLO 1.1 .txt annotations into this folder first."
        )

    lighting_by_stem: dict[str, str] = {}
    ordered_filenames: list[str] = []
    if manifest_path is not None and manifest_path.is_file():
        with manifest_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                filename = row["filename"]
                ordered_filenames.append(filename)
                lighting_by_stem[Path(filename).stem] = row.get("lighting", "unknown")

    if ordered_filenames:
        image_paths = [
            images_dir / name
            for name in ordered_filenames
            if (images_dir / name).is_file()
        ]
    else:
        image_paths = sorted(
            p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    entries: list[EvalImageEntry] = []
    missing_labels: list[Path] = []
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            missing_labels.append(label_path)
            continue
        entries.append(
            EvalImageEntry(
                image_id=image_path.stem,
                image_path=image_path,
                label_path=label_path,
                lighting=lighting_by_stem.get(image_path.stem, "unknown"),
            )
        )

    if not entries:
        raise FileNotFoundError(
            f"No YOLO label .txt files matched the {len(image_paths)} images in {images_dir}. "
            f"Hand-label the test frames in CVAT and export YOLO 1.1 labels to {labels_dir}."
        )
    if missing_labels:
        logger.warning(
            "Skipping %d/%d images without matching label files (first missing: %s)",
            len(missing_labels),
            len(image_paths),
            missing_labels[0].name,
        )
    return entries


def discover_supported_classes(weights: Path, canonical_classes: list[str]) -> list[str]:
    """Return canonical classes present in the YOLO weights file, preserving order."""
    from ultralytics import YOLO

    model_names = set(YOLO(str(weights)).names.values())
    supported = [name for name in canonical_classes if name in model_names]
    missing = [name for name in canonical_classes if name not in model_names]
    if not supported:
        raise ValueError(
            f"None of canonical classes {canonical_classes} exist in {weights} "
            f"(model has {sorted(model_names)})"
        )
    if missing:
        logger.info(
            "Model %s supports %s; missing classes %s will score 0.0 AP",
            weights,
            supported,
            missing,
        )
    return supported


def main() -> None:
    args = parse_args()
    canonical_classes, cfg, cfg_title = load_eval_config(args.config, args.section)
    canonical_id_by_name = {name: idx for idx, name in enumerate(canonical_classes)}

    weights = args.weights or Path(cfg["weights"])
    images_dir = args.images_dir or Path(cfg["images_dir"])
    labels_dir = args.labels_dir or Path(cfg["labels_dir"])
    manifest_path = args.manifest or (
        Path(cfg["manifest_csv"]) if cfg.get("manifest_csv") else None
    )
    report_json = args.report_json or Path(cfg["report_json"])
    report_md = args.report_md or Path(cfg["report_md"])

    imgsz = int(cfg.get("imgsz", 640))
    device = str(args.device if args.device is not None else cfg.get("device", "cpu"))
    eval_conf = float(cfg.get("eval_confidence", 0.001))
    operating_conf = float(cfg.get("operating_confidence", 0.25))
    iou_thr = float(cfg.get("iou_threshold", 0.50))

    entries = collect_entries(images_dir, labels_dir, manifest_path)
    supported_classes = discover_supported_classes(weights, canonical_classes)
    detector = Detector(weights, supported_classes, eval_conf, imgsz, device)

    samples: list[ImageEvalSample] = []
    started = time.perf_counter()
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
    elapsed_s = time.perf_counter() - started

    summary = evaluate_dataset(
        samples=samples,
        class_names=canonical_classes,
        operating_confidence=operating_conf,
        primary_iou=iou_thr,
        known_class_names=supported_classes,
    )
    metadata = {
        "weights": str(weights),
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "imgsz": imgsz,
        "device": device,
        "eval_confidence": eval_conf,
        "operating_confidence": operating_conf,
        "iou_threshold": iou_thr,
        "elapsed_seconds": round(elapsed_s, 2),
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(summary_to_dict(summary, metadata), indent=2),
        encoding="utf-8",
    )
    report_md.write_text(
        format_markdown_report(summary, args.title or cfg_title, metadata),
        encoding="utf-8",
    )

    logger.info(
        "Evaluated %d images in %.1fs | mAP@0.50 (present)=%.4f | mAP@0.50:0.95=%.4f | mAP@0.50 (known)=%s",
        summary.num_images,
        elapsed_s,
        summary.map50_present_classes,
        summary.map50_95_present_classes,
        f"{summary.map50_known_classes:.4f}"
        if summary.map50_known_classes is not None
        else "n/a",
    )
    for cm in summary.classes:
        logger.info(
            "  %-12s GT=%3d Pred=%3d | AP50=%.4f AP50:95=%.4f | P=%.3f R=%.3f",
            cm.class_name,
            cm.ground_truth_count,
            cm.prediction_count,
            cm.ap50,
            cm.ap50_95,
            cm.precision_at_conf,
            cm.recall_at_conf,
        )
    logger.info("Saved reports -> %s and %s", report_json, report_md)


if __name__ == "__main__":
    main()
