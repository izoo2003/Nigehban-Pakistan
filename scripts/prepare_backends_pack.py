"""Build a private Colab pack for the Phase 5.3 Kafka and TimescaleDB check."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
COPY_DIRS = ("src", "scripts", "configs", "tests")
COPY_FILES = ("requirements.txt", "pytest.ini")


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
    pack_dir = config.backends.pack_dir
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True)
    for name in COPY_DIRS:
        copy_tree(REPO_ROOT / name, pack_dir / name)
    for name in COPY_FILES:
        shutil.copy2(REPO_ROOT / name, pack_dir / name)
    # The pack is extracted on Colab, where pytest must collect tests/.
    (pack_dir / "pytest.ini").write_text(
        "[pytest]\npythonpath = src\ntestpaths = tests\n",
        encoding="utf-8",
    )
    zip_path = pack_dir.with_suffix(".zip")
    size = zip_pack(pack_dir, zip_path)
    logger.info("Wrote %s (%.1f MB)", zip_path, size / 1_000_000)


if __name__ == "__main__":
    main()
