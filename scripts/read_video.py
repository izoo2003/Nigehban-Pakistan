"""Stream the configured video and log what was read."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.ingest.video_reader import probe_video, read_frames

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    config = load_config(parse_args().config).video
    info = probe_video(config.path)
    logger.info("Video %s", config.path)
    logger.info(
        "Source %dx%d at %.2f FPS, %d frames reported",
        info.width,
        info.height,
        info.fps,
        info.frame_count,
    )
    logger.info(
        "Settings: stride=%d resize_width=%s max_frames=%s",
        config.stride,
        config.resize_width,
        config.max_frames,
    )

    kept = 0
    last_index = -1
    last_timestamp_s = 0.0
    output_size = "none"
    started = time.perf_counter()
    for frame in read_frames(
        config.path, config.stride, config.resize_width, config.max_frames
    ):
        kept += 1
        last_index = frame.index
        last_timestamp_s = frame.timestamp_s
        height, width = frame.image.shape[:2]
        output_size = f"{width}x{height}"
    elapsed_s = time.perf_counter() - started

    logger.info("Frames kept %d, last source frame index %d", kept, last_index)
    logger.info("Output size %s, last timestamp %.2f s", output_size, last_timestamp_s)
    if elapsed_s > 0:
        logger.info(
            "Elapsed %.2f s, %.1f kept frames per second", elapsed_s, kept / elapsed_s
        )


if __name__ == "__main__":
    main()
