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


@dataclass(frozen=True)
class VideoSpec:
    video_id: str
    path: Path
    split: str
    lighting: str
    interval_seconds: float
    max_frames: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    parser.add_argument(
        "--split",
        default=None,
        help="Only extract videos assigned to this split (e.g. test_set).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe configured videos and log planned extraction without writing files.",
    )
    return parser.parse_args()


def load_extraction_config(
    path: Path,
) -> tuple[list[str], Path, int | None, list[VideoSpec]]:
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

    specs: list[VideoSpec] = []
    seen_ids: set[str] = set()
    for item in section.get("videos", []):
        video_id = str(item["video_id"])
        if video_id in seen_ids:
            raise ValueError(f"Duplicate video_id in extraction.videos: {video_id!r}")
        seen_ids.add(video_id)
        max_raw = item.get("max_frames")
        specs.append(
            VideoSpec(
                video_id=video_id,
                path=Path(item["path"]),
                split=str(item.get("split", "test_set")),
                lighting=str(item.get("lighting", "day")),
                interval_seconds=float(item.get("interval_seconds", default_interval)),
                max_frames=int(max_raw) if max_raw is not None else None,
            )
        )
    return classes, output_dir, resize_width, specs


def extract_for_split(
    split: str,
    specs: list[VideoSpec],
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


def main() -> None:
    args = parse_args()
    classes, output_dir, resize_width, specs = load_extraction_config(args.config)
    if args.split is not None:
        specs = [spec for spec in specs if spec.split == args.split]
    if not specs:
        raise SystemExit(f"No matching videos configured in {args.config}")

    by_split: dict[str, list[VideoSpec]] = {}
    for spec in specs:
        by_split.setdefault(spec.split, []).append(spec)

    for split, split_specs in by_split.items():
        extract_for_split(split, split_specs, classes, output_dir, resize_width, args.dry_run)


if __name__ == "__main__":
    main()
