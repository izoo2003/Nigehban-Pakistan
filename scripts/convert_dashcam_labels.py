"""Convert dashcam VOC labels to YOLO and write empty labels for New Traffic frames."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.detection.voc_labels import convert_voc_boxes, parse_voc_xml, yolo_lines

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConvertConfig:
    classes: tuple[str, ...]
    assignment_csv: Path
    xml_dir: Path
    output_dir: Path
    review_md: Path
    target_width: int
    target_height: int
    convert_splits: tuple[str, ...]
    class_map: dict[str, str]
    drop_classes: tuple[str, ...]
    review_classes: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    return parser.parse_args()


def load_convert_config(path: Path) -> ConvertConfig:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    classes = tuple(str(name) for name in raw.get("classes", []))
    if not classes:
        raise ValueError(f"No classes defined in {path}")

    dataset = raw.get("dataset", {})
    draft = raw.get("draft_labels", {})
    if not isinstance(dataset, dict) or not isinstance(draft, dict):
        raise TypeError(f"Expected dataset and draft_labels mappings in {path}")

    class_map_raw = draft.get("class_map", {})
    if not isinstance(class_map_raw, dict) or not class_map_raw:
        raise ValueError(f"draft_labels.class_map is missing in {path}")

    return ConvertConfig(
        classes=classes,
        assignment_csv=Path(dataset["assignment_csv"]),
        xml_dir=Path(dataset["xml_dir"]),
        output_dir=Path(dataset["output_dir"]),
        review_md=Path(dataset["review_md"]),
        target_width=int(dataset["target_width"]),
        target_height=int(dataset["target_height"]),
        convert_splits=tuple(str(name) for name in dataset.get("convert_splits", [])),
        class_map={str(src): str(dst) for src, dst in class_map_raw.items()},
        drop_classes=tuple(str(name) for name in draft.get("drop_classes", [])),
        review_classes=tuple(str(name) for name in draft.get("review_classes", [])),
    )


def load_assignments(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Assignment CSV not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Assignment CSV is empty: {path}")
    return rows


def write_label_file(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(text, encoding="utf-8")


def convert_split(
    split: str,
    rows: list[dict[str, str]],
    config: ConvertConfig,
) -> tuple[Counter[str], list[str], list[str]]:
    labels_dir = config.output_dir / split / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    missing_xml: list[str] = []
    review_lines: list[str] = []

    for row in rows:
        if row["split"] != split:
            continue
        source_id = int(row["source_id"])
        xml_path = config.xml_dir / f"{source_id}.xml"
        label_path = labels_dir / f"dashcam_f{source_id:06d}.txt"
        if not xml_path.is_file():
            missing_xml.append(str(source_id))
            write_label_file(label_path, [])
            continue

        _width, _height, boxes = parse_voc_xml(xml_path)
        result = convert_voc_boxes(
            boxes,
            config.classes,
            config.class_map,
            drop_classes=config.drop_classes,
            review_classes=config.review_classes,
            target_width=config.target_width,
            target_height=config.target_height,
        )
        write_label_file(
            label_path,
            yolo_lines(result.boxes, config.target_width, config.target_height),
        )
        counts.update(box.class_name for box in result.boxes)
        for box in result.review:
            review_lines.append(
                f"- `{split}` `{source_id}` `{box.source_name}` "
                f"({box.xmin:.0f},{box.ymin:.0f})-({box.xmax:.0f},{box.ymax:.0f})"
            )
    return counts, missing_xml, review_lines


def write_val_labels_for_extracted_images(config: ConvertConfig) -> int:
    manifest_path = config.output_dir / "val" / "manifest.csv"
    if not manifest_path.is_file():
        return 0
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    labels_dir = config.output_dir / "val" / "labels"
    written = 0
    for row in rows:
        source_id = int(row["frame_index"])
        xml_path = config.xml_dir / f"{source_id}.xml"
        label_path = labels_dir / f"{Path(row['filename']).stem}.txt"
        if not xml_path.is_file():
            write_label_file(label_path, [])
            written += 1
            continue
        _width, _height, boxes = parse_voc_xml(xml_path)
        result = convert_voc_boxes(
            boxes,
            config.classes,
            config.class_map,
            drop_classes=config.drop_classes,
            review_classes=config.review_classes,
            target_width=config.target_width,
            target_height=config.target_height,
        )
        write_label_file(
            label_path,
            yolo_lines(result.boxes, config.target_width, config.target_height),
        )
        written += 1
    return written


def write_empty_new_traffic_labels(config: ConvertConfig) -> int:
    images_dir = config.output_dir / "train" / "images"
    labels_dir = config.output_dir / "train" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for image_path in sorted(images_dir.glob("new_traffic_day_*.jpg")):
        write_label_file(labels_dir / f"{image_path.stem}.txt", [])
        written += 1
    return written


def write_review_md(
    path: Path,
    missing_by_split: dict[str, list[str]],
    review_lines: list[str],
    counts_by_split: dict[str, Counter[str]],
) -> None:
    lines = [
        "# Phase 3.2 dashcam label conversion",
        "",
        "Mapped classes: `car`, `motorcycle`/`motorcycles`, `rickshaw`.",
        "`person` is dropped. `heavytraffic` and unknown names stay unlabelled for review.",
        "No `qingqi`, `van`, `truck`, `bus`, or `ambulance` boxes were invented.",
        "",
        "## Converted class counts",
        "",
    ]
    for split, counts in counts_by_split.items():
        lines.append(f"### {split}")
        if not counts:
            lines.append("- none")
        else:
            for name, count in sorted(counts.items()):
                lines.append(f"- {name}: {count}")
        lines.append("")

    lines.extend(["## Missing XML", ""])
    any_missing = False
    for split, missing in missing_by_split.items():
        if missing:
            any_missing = True
            lines.append(f"- `{split}`: {', '.join(missing)}")
    if not any_missing:
        lines.append("- none")

    lines.extend(["", "## Review boxes", ""])
    if review_lines:
        lines.extend(review_lines)
    else:
        lines.append("- none")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_convert_config(args.config)
    rows = load_assignments(config.assignment_csv)

    counts_by_split: dict[str, Counter[str]] = {}
    missing_by_split: dict[str, list[str]] = {}
    review_lines: list[str] = []
    for split in config.convert_splits:
        counts, missing, review = convert_split(split, rows, config)
        counts_by_split[split] = counts
        missing_by_split[split] = missing
        review_lines.extend(review)
        logger.info(
            "Converted %s dashcam labels: %s; missing XML %d; review boxes %d",
            split,
            dict(counts),
            len(missing),
            len(review),
        )

    val_image_labels = write_val_labels_for_extracted_images(config)
    logger.info("Wrote %d val label files matching extracted images", val_image_labels)
    empty_count = write_empty_new_traffic_labels(config)
    logger.info("Wrote %d empty New Traffic label files for CVAT", empty_count)
    write_review_md(config.review_md, missing_by_split, review_lines, counts_by_split)
    logger.info("Wrote review notes -> %s", config.review_md)


if __name__ == "__main__":
    main()
