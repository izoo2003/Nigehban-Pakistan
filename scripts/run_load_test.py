"""Run the Phase 5.4 GPU load test. Free Colab GPU only."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.detection.cuda import require_cuda
from traffic.pipeline.load_test import run_load_test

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
    args = parse_args()
    config = load_config(args.config)
    logger.info(
        "Load test on %s: feeds %s, workers %d..%d, batch %d",
        gpu_name,
        list(config.load_test.feed_counts),
        config.load_test.start_workers,
        config.load_test.max_workers,
        config.load_test.max_batch,
    )
    run_load_test(config, gpu_name, args.config)


if __name__ == "__main__":
    main()
