"""Confirm the environment can import its libraries."""

from __future__ import annotations

import logging
import sys

import cv2
import numpy as np
import torch
import ultralytics
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Python %s", sys.version.split()[0])
    logger.info("PyYAML %s", yaml.__version__)
    logger.info("NumPy %s", np.__version__)
    logger.info("OpenCV %s", cv2.__version__)
    logger.info("PyTorch %s, CUDA available: %s", torch.__version__, torch.cuda.is_available())
    logger.info("Ultralytics %s", ultralytics.__version__)


if __name__ == "__main__":
    main()
