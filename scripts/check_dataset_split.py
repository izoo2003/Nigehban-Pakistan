"""Check Phase 3 split leakage and print current class counts."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.detection.metrics import load_yolo_labels

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return raw


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def video_splits(config: dict[str, Any]) -> dict[str, str]:
    videos = config.get("extraction", {}).get("videos", [])
    mapping: dict[str, str] = {}
    for item in videos:
        video_id = str(item["video_id"])
        split = str(item["split"])
        if video_id in mapping and mapping[video_id] != split:
            raise ValueError(f"Video {video_id!r} is assigned to two splits")
        mapping[video_id] = split
    return mapping


def dashcam_ids_by_split(rows: list[dict[str, str]]) -> dict[str, set[int]]:
    ids_by_split: dict[str, set[int]] = {}
    for row in rows:
        ids_by_split.setdefault(row["split"], set()).add(int(row["source_id"]))
    return ids_by_split


def overlap_pairs(ids_by_split: dict[str, set[int]]) -> list[tuple[str, str, set[int]]]:
    names = sorted(ids_by_split)
    overlaps: list[tuple[str, str, set[int]]] = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            shared = ids_by_split[left] & ids_by_split[right]
            if shared:
                overlaps.append((left, right, shared))
    return overlaps


def count_manifest_labels(
    labels_dir: Path,
    manifest_rows: list[dict[str, str]],
    class_names: tuple[str, ...],
    image_width: int,
    image_height: int,
) -> tuple[int, Counter[str]]:
    counts: Counter[str] = Counter()
    file_count = 0
    for row in manifest_rows:
        path = labels_dir / f"{Path(row['filename']).stem}.txt"
        boxes = load_yolo_labels(path, image_width, image_height, class_names)
        counts.update(box.class_name for box in boxes)
        file_count += 1
    return file_count, counts


def count_split_labels(
    labels_dir: Path,
    class_names: tuple[str, ...],
    image_width: int,
    image_height: int,
) -> tuple[int, Counter[str]]:
    counts: Counter[str] = Counter()
    files = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []
    for path in files:
        boxes = load_yolo_labels(path, image_width, image_height, class_names)
        counts.update(box.class_name for box in boxes)
    return len(files), counts


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    classes = tuple(str(name) for name in config.get("classes", []))
    dataset = config.get("dataset", {})
    extraction = config.get("extraction", {})
    if not classes or not isinstance(dataset, dict) or not isinstance(extraction, dict):
        raise ValueError(f"Config {args.config} is missing classes, dataset, or extraction")

    output_dir = Path(dataset["output_dir"])
    assignment_csv = Path(dataset["assignment_csv"])
    width = int(dataset["target_width"])
    height = int(dataset["target_height"])

    videos = video_splits(config)
    logger.info("Video splits: %s", videos)
    video_split_values = list(videos.values())
    if len(video_split_values) != len(set(videos)):
        raise ValueError("A video_id is listed more than once")

    assignments = load_csv(assignment_csv)
    ids_by_split = dashcam_ids_by_split(assignments)
    overlaps = overlap_pairs(ids_by_split)
    if overlaps:
        left, right, shared = overlaps[0]
        sample = ", ".join(str(source_id) for source_id in sorted(shared)[:8])
        raise ValueError(f"Dashcam IDs overlap between {left} and {right}: {sample}")

    logger.info(
        "Dashcam IDs by split: %s",
        {split: len(ids) for split, ids in sorted(ids_by_split.items())},
    )
    logger.info("Dashcam overlap: 0")

    video_ids_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test_set"):
        manifest = output_dir / split / "manifest.csv"
        if not manifest.is_file():
            logger.info("No manifest yet for split %s", split)
            continue
        rows = load_csv(manifest)
        video_ids_by_split[split] = {row["video_id"] for row in rows}
        logger.info(
            "Manifest %s: %d images, sources %s",
            split,
            len(rows),
            sorted(video_ids_by_split[split]),
        )

    names = sorted(video_ids_by_split)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            shared_videos = video_ids_by_split[left] & video_ids_by_split[right]
            if shared_videos:
                raise ValueError(
                    f"Video sources overlap between {left} and {right}: {sorted(shared_videos)}"
                )
    logger.info("Video-source overlap across extracted manifests: 0")

    for split in ("train", "val", "test_set"):
        labels_dir = output_dir / split / "labels"
        manifest = output_dir / split / "manifest.csv"
        if split == "val" and manifest.is_file():
            file_count, counts = count_manifest_labels(
                labels_dir, load_csv(manifest), classes, width, height
            )
        else:
            file_count, counts = count_split_labels(labels_dir, classes, width, height)
        logger.info(
            "Class counts %s: %d label files, %s, total boxes %d",
            split,
            file_count,
            dict(counts),
            sum(counts.values()),
        )


if __name__ == "__main__":
    main()
