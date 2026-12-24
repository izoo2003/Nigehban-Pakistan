"""Extract sampled frames and a video-provenance manifest for Phase 3 labelling."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.detection.dataset_split import (
    FrameAssignment,
    SequenceSpec,
    assert_disjoint_splits,
    assign_sequence_splits,
    sample_ids,
    sequence_frame_ids,
    validate_sequence_ranges,
)
from traffic.ingest.video_reader import probe_video, read_frames

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "filename",
    "video_id",
    "split",
    "lighting",
    "frame_index",
    "timestamp_s",
    "width",
    "height",
)
ASSIGNMENT_COLUMNS: tuple[str, ...] = (
    "source_id",
    "filename",
    "split",
    "lighting",
    "sequence_id",
)


@dataclass(frozen=True)
class VideoSpec:
    video_id: str
    path: Path
    split: str
    lighting: str
    interval_seconds: float
    max_frames: int | None


@dataclass(frozen=True)
class ExtractionConfig:
    classes: list[str]
    output_dir: Path
    resize_width: int | None
    videos: list[VideoSpec]
    sequences: list[SequenceSpec]
    dashcam_folder: Path | None
    train_split: str
    assignment_csv: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    parser.add_argument(
        "--split",
        default=None,
        help="Only extract sources assigned to this split (e.g. test_set).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe configured sources and log planned extraction without writing files.",
    )
    return parser.parse_args()


def load_extraction_config(path: Path) -> ExtractionConfig:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    classes = [str(c) for c in raw.get("classes", [])]
    if not classes:
        raise ValueError(f"No classes defined in {path}")

    section = raw.get("extraction", {})
    if not isinstance(section, dict):
        raise TypeError(f"Expected 'extraction' mapping in {path}")

    output_dir = Path(section.get("output_dir", "data/phase3"))
    resize_raw = section.get("resize_width")
    resize_width = int(resize_raw) if resize_raw is not None else None
    default_interval = float(section.get("default_interval_seconds", 15.0))

    videos: list[VideoSpec] = []
    seen_ids: set[str] = set()
    for item in section.get("videos", []):
        video_id = str(item["video_id"])
        if video_id in seen_ids:
            raise ValueError(f"Duplicate video_id in extraction.videos: {video_id!r}")
        seen_ids.add(video_id)
        max_raw = item.get("max_frames")
        videos.append(
            VideoSpec(
                video_id=video_id,
                path=Path(item["path"]),
                split=str(item.get("split", "test_set")),
                lighting=str(item.get("lighting", "day")),
                interval_seconds=float(item.get("interval_seconds", default_interval)),
                max_frames=int(max_raw) if max_raw is not None else None,
            )
        )

    sequences: list[SequenceSpec] = []
    for item in section.get("image_sequences", []):
        sequence_id = str(item["sequence_id"])
        if sequence_id in seen_ids:
            raise ValueError(f"Duplicate source id in extraction config: {sequence_id!r}")
        seen_ids.add(sequence_id)
        max_raw = item.get("max_frames")
        sequences.append(
            SequenceSpec(
                sequence_id=sequence_id,
                path=Path(item["path"]),
                split=str(item.get("split", "test_set")),
                lighting=str(item.get("lighting", "night")),
                id_start=int(item["id_start"]),
                id_end=int(item["id_end"]),
                interval_frames=int(item.get("interval_frames", 1)),
                max_frames=int(max_raw) if max_raw is not None else None,
            )
        )
    validate_sequence_ranges(sequences)

    dashcam_folder: Path | None = None
    train_split = "train"
    assignment_csv: Path | None = None
    train_section = section.get("dashcam_train")
    if isinstance(train_section, dict):
        dashcam_folder = Path(train_section["path"])
        train_split = str(train_section.get("split", "train"))
        assignment_raw = train_section.get("assignment_csv")
        assignment_csv = Path(assignment_raw) if assignment_raw else None

    return ExtractionConfig(
        classes=classes,
        output_dir=output_dir,
        resize_width=resize_width,
        videos=videos,
        sequences=sequences,
        dashcam_folder=dashcam_folder,
        train_split=train_split,
        assignment_csv=assignment_csv,
    )


def _resize_width(image: Any, width: int | None) -> Any:
    if width is None:
        return image
    height, source_width = image.shape[:2]
    if width == source_width:
        return image
    new_height = max(1, round(height * width / source_width))
    interpolation = cv2.INTER_AREA if width < source_width else cv2.INTER_LINEAR
    return cv2.resize(image, (width, new_height), interpolation=interpolation)


def _clear_split_images(images_dir: Path) -> None:
    if not images_dir.is_dir():
        return
    for path in images_dir.glob("*.jpg"):
        path.unlink()


def extract_videos(
    specs: list[VideoSpec],
    images_dir: Path,
    resize_width: int | None,
    dry_run: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        if not spec.path.is_file():
            raise FileNotFoundError(
                f"Configured video '{spec.video_id}' not found: {spec.path}"
            )
        info = probe_video(spec.path)
        stride = max(1, round(info.fps * spec.interval_seconds))
        est_frames = max(1, info.frame_count // stride)
        if spec.max_frames is not None:
            est_frames = min(est_frames, spec.max_frames)

        logger.info(
            "Video %s (%s, %s): %dx%d @ %.2f FPS -> stride %d (~%.1fs), planned ~%d frames",
            spec.video_id,
            spec.split,
            spec.lighting,
            info.width,
            info.height,
            info.fps,
            stride,
            spec.interval_seconds,
            est_frames,
        )
        if dry_run:
            continue

        saved = 0
        for frame in read_frames(
            spec.path, stride=stride, resize_width=resize_width, max_frames=spec.max_frames
        ):
            image_id = f"{spec.video_id}_f{frame.index:06d}"
            filename = f"{image_id}.jpg"
            out_path = images_dir / filename
            if not cv2.imwrite(str(out_path), frame.image):
                raise OSError(f"Failed to write frame image: {out_path}")
            height, width = frame.image.shape[:2]
            rows.append(
                {
                    "image_id": image_id,
                    "filename": filename,
                    "video_id": spec.video_id,
                    "split": spec.split,
                    "lighting": spec.lighting,
                    "frame_index": frame.index,
                    "timestamp_s": round(frame.timestamp_s, 3),
                    "width": width,
                    "height": height,
                }
            )
            saved += 1
        logger.info("Saved %d frames for %s -> %s", saved, spec.video_id, images_dir)
    return rows


def extract_sequences(
    specs: list[SequenceSpec],
    images_dir: Path,
    resize_width: int | None,
    dry_run: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        source_ids = sequence_frame_ids(spec.path, spec)
        sampled = sample_ids(source_ids, spec.interval_frames, spec.max_frames)
        logger.info(
            "Sequence %s (%s, %s): ids %d-%d, %d source frames, sampling every %d, planned %d",
            spec.sequence_id,
            spec.split,
            spec.lighting,
            spec.id_start,
            spec.id_end,
            len(source_ids),
            spec.interval_frames,
            len(sampled),
        )
        if dry_run:
            continue

        saved = 0
        for source_id in sampled:
            src_path = spec.path / f"{source_id}.jpg"
            image = cv2.imread(str(src_path))
            if image is None:
                raise OSError(f"Failed to read sequence frame: {src_path}")
            image = _resize_width(image, resize_width)
            image_id = f"{spec.sequence_id}_f{source_id:06d}"
            filename = f"{image_id}.jpg"
            out_path = images_dir / filename
            if not cv2.imwrite(str(out_path), image):
                raise OSError(f"Failed to write frame image: {out_path}")
            height, width = image.shape[:2]
            rows.append(
                {
                    "image_id": image_id,
                    "filename": filename,
                    "video_id": spec.sequence_id,
                    "split": spec.split,
                    "lighting": spec.lighting,
                    "frame_index": source_id,
                    "timestamp_s": "",
                    "width": width,
                    "height": height,
                }
            )
            saved += 1
        logger.info("Saved %d frames for %s -> %s", saved, spec.sequence_id, images_dir)
    return rows


def write_assignment_csv(path: Path, assignments: list[FrameAssignment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ASSIGNMENT_COLUMNS))
        writer.writeheader()
        for item in assignments:
            writer.writerow(
                {
                    "source_id": item.source_id,
                    "filename": item.filename,
                    "split": item.split,
                    "lighting": item.lighting,
                    "sequence_id": item.sequence_id,
                }
            )


def extract_for_split(
    split: str,
    videos: list[VideoSpec],
    sequences: list[SequenceSpec],
    classes: list[str],
    output_dir: Path,
    resize_width: int | None,
    dry_run: bool,
) -> None:
    split_dir = output_dir / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    manifest_path = split_dir / "manifest.csv"
    classes_path = split_dir / "classes.txt"

    if not dry_run:
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        classes_path.write_text("\n".join(classes) + "\n", encoding="utf-8")
        _clear_split_images(images_dir)

    rows = extract_videos(videos, images_dir, resize_width, dry_run)
    rows.extend(extract_sequences(sequences, images_dir, resize_width, dry_run))

    if not dry_run:
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        logger.info(
            "Split '%s' ready: %d images | manifest -> %s | labels folder -> %s",
            split,
            len(rows),
            manifest_path,
            labels_dir,
        )


def write_dashcam_assignments(config: ExtractionConfig, dry_run: bool) -> None:
    if config.dashcam_folder is None:
        return
    holdout = [spec for spec in config.sequences if spec.split != config.train_split]
    assignments = assign_sequence_splits(
        config.dashcam_folder, holdout, train_split=config.train_split
    )
    assert_disjoint_splits(assignments, train_split=config.train_split)
    counts: dict[str, int] = {}
    for item in assignments:
        counts[item.split] = counts.get(item.split, 0) + 1
    summary = ", ".join(f"{split} {count}" for split, count in sorted(counts.items()))
    logger.info("Dashcam assignment: %s, %d total", summary, len(assignments))
    if dry_run or config.assignment_csv is None:
        return
    write_assignment_csv(config.assignment_csv, assignments)
    logger.info("Wrote dashcam split list -> %s", config.assignment_csv)


def main() -> None:
    args = parse_args()
    config = load_extraction_config(args.config)
    videos = config.videos
    sequences = config.sequences
    if args.split is not None:
        videos = [spec for spec in videos if spec.split == args.split]
        sequences = [spec for spec in sequences if spec.split == args.split]
    if not videos and not sequences:
        raise SystemExit(f"No matching sources configured in {args.config}")

    write_dashcam_assignments(config, args.dry_run)

    splits = sorted({spec.split for spec in videos} | {spec.split for spec in sequences})
    for split in splits:
        if split == "unused":
            logger.info("Skipping extraction for unused buffer ranges")
            continue
        extract_for_split(
            split,
            [spec for spec in videos if spec.split == split],
            [spec for spec in sequences if spec.split == split],
            config.classes,
            config.output_dir,
            config.resize_width,
            args.dry_run,
        )


if __name__ == "__main__":
    main()
