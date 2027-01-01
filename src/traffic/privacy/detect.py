"""Dedicated face and license-plate detectors used only for publishing."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.detection.detector import Detector
from traffic.privacy.blur import Box, box_area_fraction

logger = logging.getLogger(__name__)


class FaceDetector:
    """OpenCV YuNet face detector."""

    def __init__(
        self,
        weights: Path,
        confidence: float,
        nms: float,
        top_k: int,
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"Face weights not found: {weights}")
        self._model = cv2.FaceDetectorYN.create(
            str(weights), "", (320, 320), confidence, nms, top_k
        )
        logger.info("Loaded face detector %s", weights)

    def detect(self, image: NDArray[np.uint8]) -> list[Box]:
        height, width = image.shape[:2]
        self._model.setInputSize((width, height))
        _ok, faces = self._model.detect(image)
        if faces is None:
            return []
        boxes: list[Box] = []
        for row in faces:
            x = float(row[0])
            y = float(row[1])
            box_w = float(row[2])
            box_h = float(row[3])
            boxes.append((x, y, x + box_w, y + box_h))
        return boxes


class PlateDetector:
    """YOLO license-plate detector."""

    def __init__(
        self,
        weights: Path,
        class_name: str,
        confidence: float,
        imgsz: int,
        device: str,
        max_area_fraction: float,
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"Plate weights not found: {weights}")
        if not 0 < max_area_fraction <= 1:
            raise ValueError(
                f"max_area_fraction must be in (0, 1], got {max_area_fraction}"
            )
        self._detector = Detector(weights, (class_name,), confidence, imgsz, device)
        self._max_area_fraction = max_area_fraction

    def detect(self, image: NDArray[np.uint8]) -> list[Box]:
        height, width = image.shape[:2]
        boxes: list[Box] = []
        for detection in self._detector.detect(image):
            if box_area_fraction(detection.xyxy, width, height) > self._max_area_fraction:
                logger.debug("Dropped oversized plate box %s", detection.xyxy)
                continue
            boxes.append(detection.xyxy)
        return boxes
