"""Write draft YOLO labels and a review list for the Phase 3.1 test set."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.detection.detector import Detection, Detector
from traffic.detection.draw import class_color, draw_labeled_box
from traffic.detection.voc_labels import (
    MappedBox,
    box_area_frac,
    convert_voc_boxes,
    parse_voc_xml,
    scale_xyxy,
    yolo_lines,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DraftConfig:
    classes: tuple[str, ...]
    images_dir: Path
    labels_dir: Path
    manifest_csv: Path
    xml_dir: Path
    preview_dir: Path
    review_md: Path
    day_weights: Path
    day_classes: tuple[str, ...]
    confidence: float
    imgsz: int
    device: str
    small_box_area_frac: float
    class_map: dict[str, str]
    drop_classes: tuple[str, ...]
    review_classes: tuple[str, ...]
    qingqi_review_classes: tuple[str, ...]


@dataclass(frozen=True)
class ReviewItem:
    image_id: str
    reason: str
    detail: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    return parser.parse_args()


def load_draft_config(path: Path) -> DraftConfig:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    classes = tuple(str(name) for name in raw.get("classes", []))
    if not classes:
        raise ValueError(f"No classes defined in {path}")

    baseline = raw.get("baseline", {})
    draft = raw.get("draft_labels", {})
    if not isinstance(baseline, dict) or not isinstance(draft, dict):
        raise TypeError(f"Expected baseline and draft_labels mappings in {path}")

    class_map_raw = draft.get("class_map", {})
    if not isinstance(class_map_raw, dict) or not class_map_raw:
        raise ValueError(f"draft_labels.class_map is missing in {path}")

    return DraftConfig(
        classes=classes,
        images_dir=Path(baseline["images_dir"]),
        labels_dir=Path(baseline["labels_dir"]),
        manifest_csv=Path(baseline["manifest_csv"]),
        xml_dir=Path(draft["xml_dir"]),
        preview_dir=Path(draft["preview_dir"]),
        review_md=Path(draft["review_md"]),
        day_weights=Path(draft["day_weights"]),
        day_classes=tuple(str(name) for name in draft.get("day_classes", [])),
        confidence=float(draft["confidence"]),
        imgsz=int(draft["imgsz"]),
        device=str(draft["device"]),
        small_box_area_frac=float(draft["small_box_area_frac"]),
        class_map={str(src): str(dst) for src, dst in class_map_raw.items()},
        drop_classes=tuple(str(name) for name in draft.get("drop_classes", [])),
        review_classes=tuple(str(name) for name in draft.get("review_classes", [])),
        qingqi_review_classes=tuple(
            str(name) for name in draft.get("qingqi_review_classes", [])
        ),
    )


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def mapped_from_detection(
    detection: Detection, class_names: tuple[str, ...]
) -> MappedBox:
    if detection.class_name not in class_names:
        raise ValueError(f"Day draft class {detection.class_name!r} is not canonical")
    return MappedBox(
        class_id=class_names.index(detection.class_name),
        class_name=detection.class_name,
        source_name=detection.class_name,
        xyxy=detection.xyxy,
    )


def write_label_file(path: Path, boxes: list[MappedBox], width: int, height: int) -> None:
    lines = yolo_lines(boxes, width, height)
    text = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(text, encoding="utf-8")


def draw_draft_preview(
    image: Any, boxes: list[MappedBox], flagged: list[tuple[str, tuple[float, float, float, float]]]
) -> Any:
    canvas = image.copy()
    for box in boxes:
        draw_labeled_box(
            canvas, box.xyxy, box.class_name, class_color(box.class_id)
        )
    for label, xyxy in flagged:
        draw_labeled_box(canvas, xyxy, label, (0, 165, 255))
    return canvas


def collect_box_reviews(
    image_id: str,
    lighting: str,
    boxes: list[MappedBox],
    width: int,
    height: int,
    small_box_area_frac: float,
    qingqi_review_classes: tuple[str, ...],
) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    if lighting == "night":
        items.append(
            ReviewItem(image_id, "night_glare", "Night frame: check glare and missed vehicles")
        )
    for box in boxes:
        if box.class_name in qingqi_review_classes or box.source_name in qingqi_review_classes:
            items.append(
                ReviewItem(
                    image_id,
                    "rickshaw_vs_qingqi",
                    f"{box.source_name} box at {tuple(round(v, 1) for v in box.xyxy)}",
                )
            )
        if lighting == "day" and box.class_name in {"bus", "truck"}:
            items.append(
                ReviewItem(
                    image_id,
                    "day_bus_or_truck",
                    f"{box.class_name} may be a rickshaw, van, or local bus",
                )
            )
        if box_area_frac(box.xyxy, width, height) < small_box_area_frac:
            items.append(
                ReviewItem(
                    image_id,
                    "distant_vehicle",
                    f"Small {box.class_name} box at {tuple(round(v, 1) for v in box.xyxy)}",
                )
            )
    return items


def write_review_markdown(
    path: Path,
    image_count: int,
    label_counts: Counter[str],
    review_items: list[ReviewItem],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_reason: dict[str, list[ReviewItem]] = {}
    for item in review_items:
        by_reason.setdefault(item.reason, []).append(item)

    lines = [
        "# Phase 3.1 draft label review",
        "",
        "These labels are a draft, not the final test set.",
        "Correct missed vehicles and class names before running the baseline.",
        "",
        f"- Images: {image_count}",
        f"- Draft boxes: {sum(label_counts.values())}",
        "",
        "## Draft class counts",
        "",
    ]
    for class_name, count in label_counts.items():
        lines.append(f"- {class_name}: {count}")
    lines.extend(["", "## Hard cases", ""])

    titles = {
        "rickshaw_vs_qingqi": "Rickshaw vs Qingqi",
        "heavytraffic": "Unmapped heavytraffic boxes",
        "night_glare": "Night glare",
        "distant_vehicle": "Distant or small vehicles",
        "day_bus_or_truck": "Day bus/truck boxes that may be rickshaw or van",
        "missing_xml": "Missing XML",
    }
    for reason, title in titles.items():
        items = by_reason.get(reason, [])
        lines.append(f"### {title} ({len(items)})")
        lines.append("")
        if not items:
            lines.append("- none")
        else:
            for item in items:
                lines.append(f"- `{item.image_id}`: {item.detail}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_draft_config(args.config)
    rows = load_manifest(config.manifest_csv)

    config.labels_dir.mkdir(parents=True, exist_ok=True)
    config.preview_dir.mkdir(parents=True, exist_ok=True)

    detector: Detector | None = None
    label_counts: Counter[str] = Counter({name: 0 for name in config.classes})
    review_items: list[ReviewItem] = []
    written = 0

    for row in rows:
        image_id = row["image_id"]
        image_path = config.images_dir / row["filename"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Failed to read test image: {image_path}")
        height, width = image.shape[:2]
        lighting = row.get("lighting", "")
        boxes: list[MappedBox] = []
        flagged_draw: list[tuple[str, tuple[float, float, float, float]]] = []

        if lighting == "night":
            xml_path = config.xml_dir / f"{int(row['frame_index'])}.xml"
            if not xml_path.is_file():
                review_items.append(
                    ReviewItem(image_id, "missing_xml", f"No XML at {xml_path}")
                )
            else:
                _src_w, _src_h, voc_boxes = parse_voc_xml(xml_path)
                converted = convert_voc_boxes(
                    voc_boxes,
                    config.classes,
                    config.class_map,
                    config.drop_classes,
                    config.review_classes,
                    width,
                    height,
                )
                boxes = list(converted.boxes)
                for voc_box in converted.review:
                    xyxy = scale_xyxy(voc_box, width, height)
                    flagged_draw.append((f"review:{voc_box.source_name}", xyxy))
                    review_items.append(
                        ReviewItem(
                            image_id,
                            "heavytraffic",
                            f"{voc_box.source_name} box needs a bus/truck decision",
                        )
                    )
                    if box_area_frac(xyxy, width, height) < config.small_box_area_frac:
                        review_items.append(
                            ReviewItem(
                                image_id,
                                "distant_vehicle",
                                f"Small {voc_box.source_name} box at "
                                f"{tuple(round(v, 1) for v in xyxy)}",
                            )
                        )
        else:
            if detector is None:
                detector = Detector(
                    weights=config.day_weights,
                    class_names=config.day_classes,
                    confidence=config.confidence,
                    imgsz=config.imgsz,
                    device=config.device,
                )
            detections = detector.detect(image)
            boxes = [
                mapped_from_detection(detection, config.classes)
                for detection in detections
            ]

        write_label_file(config.labels_dir / f"{image_id}.txt", boxes, width, height)
        preview = draw_draft_preview(image, boxes, flagged_draw)
        preview_path = config.preview_dir / f"{image_id}.jpg"
        if not cv2.imwrite(str(preview_path), preview):
            raise OSError(f"Failed to write preview: {preview_path}")

        for box in boxes:
            label_counts[box.class_name] += 1
        review_items.extend(
            collect_box_reviews(
                image_id,
                lighting,
                boxes,
                width,
                height,
                config.small_box_area_frac,
                config.qingqi_review_classes,
            )
        )
        written += 1
        logger.info(
            "Draft %s (%s): %d boxes, preview %s",
            image_id,
            lighting,
            len(boxes),
            preview_path.name,
        )

    write_review_markdown(config.review_md, written, label_counts, review_items)
    logger.info(
        "Wrote %d draft label files -> %s | review -> %s",
        written,
        config.labels_dir,
        config.review_md,
    )


if __name__ == "__main__":
    main()
