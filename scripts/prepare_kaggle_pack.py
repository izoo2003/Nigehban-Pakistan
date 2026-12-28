"""Resize local train/val frames and write a private Kaggle YOLO pack."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.detection.kaggle_pack import PackConfig, SplitPackResult, build_kaggle_pack

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3.yaml", type=Path)
    return parser.parse_args()


def load_pack_config(path: Path) -> PackConfig:
    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    classes = tuple(str(name) for name in raw.get("classes", []))
    if not classes:
        raise ValueError(f"No classes defined in {path}")

    pack = raw.get("kaggle_pack", {})
    if not isinstance(pack, dict) or not pack:
        raise ValueError(f"kaggle_pack section is missing in {path}")

    return PackConfig(
        classes=classes,
        assignment_csv=Path(pack["assignment_csv"]),
        dashcam_dir=Path(pack["dashcam_dir"]),
        train_labels_dir=Path(pack["train_labels_dir"]),
        val_labels_dir=Path(pack["val_labels_dir"]),
        new_traffic_images_dir=Path(pack["new_traffic_images_dir"]),
        output_dir=Path(pack["output_dir"]),
        target_width=int(pack["target_width"]),
        target_height=int(pack["target_height"]),
    )


def log_split(result: SplitPackResult) -> None:
    logger.info(
        "%s: %d images, %d labels, %d boxes, %s",
        result.split,
        result.images,
        result.labels,
        result.boxes,
        result.class_counts,
    )


def main() -> None:
    args = parse_args()
    config = load_pack_config(args.config)
    train_result, val_result = build_kaggle_pack(config)
    log_split(train_result)
    log_split(val_result)
    logger.info("Wrote Kaggle pack -> %s", config.output_dir)
    logger.info("Test set was not copied into the pack")


if __name__ == "__main__":
    main()
