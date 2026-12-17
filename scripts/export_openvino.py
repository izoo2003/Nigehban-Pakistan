"""Export the configured YOLO weights to an OpenVINO model folder."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def folder_size_mb(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def main() -> None:
    from ultralytics import YOLO

    detection = load_config(parse_args().config).detection
    if not detection.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {detection.weights}")

    logger.info("Exporting %s to OpenVINO at imgsz %d (FP32)", detection.weights, detection.imgsz)
    started = time.perf_counter()
    output = Path(
        YOLO(str(detection.weights)).export(
            format="openvino", imgsz=detection.imgsz, device="cpu"
        )
    )
    logger.info(
        "Exported in %.1f s -> %s (%.1f MB): %s",
        time.perf_counter() - started,
        output,
        folder_size_mb(output),
        sorted(f.name for f in output.iterdir()),
    )


if __name__ == "__main__":
    main()
