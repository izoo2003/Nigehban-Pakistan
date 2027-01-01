"""Export the Phase 3 local weights to a TensorRT FP16 engine. GPU only."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.detection.cuda import require_cuda

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    try:
        gpu_name = require_cuda()
    except RuntimeError as exc:
        sys.exit(str(exc))

    from ultralytics import YOLO

    config = load_config(parse_args().config)
    tensorrt = config.tensorrt
    if not tensorrt.weights.is_file():
        raise FileNotFoundError(f"Weights not found: {tensorrt.weights}")

    logger.info(
        "Exporting %s to TensorRT FP16 on %s (imgsz %d, dynamic batch 1..%d)",
        tensorrt.weights,
        gpu_name,
        tensorrt.imgsz,
        tensorrt.max_batch,
    )
    started = time.perf_counter()
    exported = Path(
        YOLO(str(tensorrt.weights)).export(
            format="engine",
            imgsz=tensorrt.imgsz,
            quantize=16,
            dynamic=True,
            batch=tensorrt.max_batch,
            device=0,
        )
    )
    tensorrt.engine.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != tensorrt.engine.resolve():
        shutil.copy2(exported, tensorrt.engine)
    size_mb = tensorrt.engine.stat().st_size / 1e6
    logger.info(
        "Exported in %.1f s -> %s (%.1f MB) on %s",
        time.perf_counter() - started,
        tensorrt.engine,
        size_mb,
        gpu_name,
    )


if __name__ == "__main__":
    main()
