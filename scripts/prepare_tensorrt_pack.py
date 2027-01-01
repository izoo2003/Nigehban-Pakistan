"""Build a private Colab pack for the Phase 5.2 TensorRT run."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.ingest.video_reader import read_frames

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
COPY_DIRS = ("src", "scripts", "configs")
TEST_SET = Path("data/phase3/test_set")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def copy_tree(source: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        source,
        dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ruff_cache"),
    )


def write_timing_frames(config_path: Path, dest: Path) -> int:
    import cv2

    config = load_config(config_path)
    dest.mkdir(parents=True, exist_ok=True)
    needed = config.tensorrt.warmup + config.tensorrt.frames
    written = 0
    for frame in read_frames(
        config.video.path,
        config.video.stride,
        config.video.resize_width,
        needed,
    ):
        path = dest / f"frame_{frame.index:06d}.jpg"
        if not cv2.imwrite(str(path), frame.image):
            raise OSError(f"Failed to write {path}")
        written += 1
    if written < needed:
        raise ValueError(f"Video gave {written} frames, need {needed}")
    return written


def zip_pack(pack_dir: Path, zip_path: Path) -> int:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(pack_dir.rglob("*")):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(pack_dir.parent))
    return zip_path.stat().st_size


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    tensorrt = config.tensorrt
    pack_dir = tensorrt.pack_dir
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True)

    if not tensorrt.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {tensorrt.weights}")
    if not TEST_SET.is_dir():
        raise FileNotFoundError(f"Frozen test set not found: {TEST_SET}")

    for name in COPY_DIRS:
        copy_tree(REPO_ROOT / name, pack_dir / name)
    weights_dest = pack_dir / tensorrt.weights
    weights_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tensorrt.weights, weights_dest)
    copy_tree(REPO_ROOT / TEST_SET, pack_dir / TEST_SET)
    video_dest = pack_dir / config.video.path
    video_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.video.path, video_dest)
    frames = write_timing_frames(args.config, pack_dir / "timing_frames")
    zip_path = pack_dir.parent / "colab_pack.zip"
    size = zip_pack(pack_dir, zip_path)
    logger.info(
        "Packed %d timing frames, test set, weights and code -> %s (%.1f MB)",
        frames,
        zip_path,
        size / 1e6,
    )
    logger.info("Keep the zip private. Frames can show faces and number plates.")


if __name__ == "__main__":
    main()
