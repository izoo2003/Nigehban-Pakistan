"""Build a YOLO train/val pack for Kaggle. The frozen test set is never copied."""

from __future__ import annotations

import csv
import logging
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml

from traffic.detection.metrics import load_yolo_labels

logger = logging.getLogger(__name__)

PACK_SPLITS = ("train", "val")
FORBIDDEN_SPLITS = ("test_set", "unused")


@dataclass(frozen=True)
class PackConfig:
    classes: tuple[str, ...]
    assignment_csv: Path
    dashcam_dir: Path
    train_labels_dir: Path
    val_labels_dir: Path
    new_traffic_images_dir: Path
    output_dir: Path
    target_width: int
    target_height: int


@dataclass(frozen=True)
class SplitPackResult:
    split: str
    images: int
    labels: int
    boxes: int
    class_counts: dict[str, int]


def dashcam_stem(source_id: int) -> str:
    return f"dashcam_f{source_id:06d}"


def load_assignments(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Assignment CSV not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Assignment CSV is empty: {path}")
    return rows


def ids_for_split(rows: Sequence[dict[str, str]], split: str) -> list[int]:
    return [int(row["source_id"]) for row in rows if row["split"] == split]


def assert_no_forbidden_ids(rows: Sequence[dict[str, str]], packed_ids: set[int]) -> None:
    forbidden = {
        int(row["source_id"])
        for row in rows
        if row["split"] in FORBIDDEN_SPLITS
    }
    leaked = sorted(packed_ids & forbidden)
    if leaked:
        sample = ", ".join(str(source_id) for source_id in leaked[:8])
        raise ValueError(f"Pack contains held-out dashcam IDs: {sample}")


def resize_image(source: Path, dest: Path, width: int, height: int) -> None:
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {source}")
    if image.shape[1] != width or image.shape[0] != height:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise OSError(f"Could not write image: {dest}")


def copy_label(source: Path, dest: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Label file not found: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def write_data_yaml(path: Path, classes: Sequence[str]) -> None:
    # Omit `path` so Ultralytics uses the YAML folder on Kaggle or Colab.
    # A relative `path: .` would resolve against the notebook working directory.
    payload = {
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(classes)},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_classes_txt(path: Path, classes: Sequence[str]) -> None:
    path.write_text("\n".join(classes) + "\n", encoding="utf-8")


def count_split(
    images_dir: Path,
    labels_dir: Path,
    classes: Sequence[str],
    width: int,
    height: int,
) -> SplitPackResult:
    image_stems = {path.stem for path in images_dir.glob("*.jpg")}
    label_stems = {path.stem for path in labels_dir.glob("*.txt")}
    missing_labels = sorted(image_stems - label_stems)
    missing_images = sorted(label_stems - image_stems)
    if missing_labels or missing_images:
        raise ValueError(
            f"{images_dir.parent.name}/{images_dir.name} pair mismatch: "
            f"missing labels {missing_labels[:5]}, missing images {missing_images[:5]}"
        )

    counts: Counter[str] = Counter()
    boxes = 0
    for stem in sorted(image_stems):
        parsed = load_yolo_labels(labels_dir / f"{stem}.txt", width, height, tuple(classes))
        counts.update(box.class_name for box in parsed)
        boxes += len(parsed)
    split = images_dir.name
    return SplitPackResult(
        split=split,
        images=len(image_stems),
        labels=len(label_stems),
        boxes=boxes,
        class_counts=dict(counts),
    )


def reset_pack_dirs(output_dir: Path) -> None:
    for split in PACK_SPLITS:
        for kind in ("images", "labels"):
            folder = output_dir / kind / split
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)


def pack_dashcam_split(
    split: str,
    source_ids: Sequence[int],
    config: PackConfig,
) -> None:
    labels_dir = config.train_labels_dir if split == "train" else config.val_labels_dir
    for source_id in source_ids:
        stem = dashcam_stem(source_id)
        source_image = config.dashcam_dir / f"{source_id}.jpg"
        if not source_image.is_file():
            raise FileNotFoundError(f"Dashcam image not found: {source_image}")
        resize_image(
            source_image,
            config.output_dir / "images" / split / f"{stem}.jpg",
            config.target_width,
            config.target_height,
        )
        copy_label(
            labels_dir / f"{stem}.txt",
            config.output_dir / "labels" / split / f"{stem}.txt",
        )


def pack_new_traffic(config: PackConfig) -> int:
    written = 0
    for image_path in sorted(config.new_traffic_images_dir.glob("new_traffic_day_*.jpg")):
        resize_image(
            image_path,
            config.output_dir / "images" / "train" / image_path.name,
            config.target_width,
            config.target_height,
        )
        copy_label(
            config.train_labels_dir / f"{image_path.stem}.txt",
            config.output_dir / "labels" / "train" / f"{image_path.stem}.txt",
        )
        written += 1
    if written == 0:
        raise FileNotFoundError(
            f"No new_traffic_day images found in {config.new_traffic_images_dir}"
        )
    return written


def build_kaggle_pack(config: PackConfig) -> tuple[SplitPackResult, SplitPackResult]:
    rows = load_assignments(config.assignment_csv)
    train_ids = ids_for_split(rows, "train")
    val_ids = ids_for_split(rows, "val")
    if not train_ids or not val_ids:
        raise ValueError("Assignment CSV must contain both train and val dashcam IDs")
    assert_no_forbidden_ids(rows, set(train_ids) | set(val_ids))

    config.output_dir.mkdir(parents=True, exist_ok=True)
    reset_pack_dirs(config.output_dir)
    pack_dashcam_split("train", train_ids, config)
    new_traffic_count = pack_new_traffic(config)
    pack_dashcam_split("val", val_ids, config)
    write_data_yaml(config.output_dir / "data.yaml", config.classes)
    write_classes_txt(config.output_dir / "classes.txt", config.classes)

    train_result = count_split(
        config.output_dir / "images" / "train",
        config.output_dir / "labels" / "train",
        config.classes,
        config.target_width,
        config.target_height,
    )
    val_result = count_split(
        config.output_dir / "images" / "val",
        config.output_dir / "labels" / "val",
        config.classes,
        config.target_width,
        config.target_height,
    )
    logger.info("Packed %d New Traffic train images", new_traffic_count)
    return train_result, val_result
