"""Vehicle detection with an Ultralytics YOLO model."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


def resolve_class_ids(model_names: Mapping[int, str], wanted: Sequence[str]) -> list[int]:
    """Map class names to the model's numeric class IDs, in the order requested."""
    by_name = {name: class_id for class_id, name in model_names.items()}
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise ValueError(
            f"Classes not in model: {missing}. Available: {sorted(by_name)}"
        )
    return [by_name[name] for name in wanted]


class Detector:
    """Loads a YOLO model once and runs it on BGR frames, one at a time or in a batch."""

    def __init__(
        self,
        weights: Path,
        class_names: Sequence[str],
        confidence: float,
        imgsz: int,
        device: str,
    ) -> None:
        from ultralytics import YOLO

        self._model: YOLO = YOLO(str(weights))
        self._names: dict[int, str] = dict(self._model.names)
        self._class_ids = resolve_class_ids(self._names, class_names)
        self._confidence = confidence
        self._imgsz = imgsz
        self._device = device
        self._last_speed_ms: dict[str, float] = {}
        logger.info(
            "Loaded %s, classes %s -> ids %s",
            weights,
            list(class_names),
            self._class_ids,
        )

    @property
    def last_speed_ms(self) -> dict[str, float]:
        """Ultralytics' preprocess/inference/postprocess times for the last call."""
        return self._last_speed_ms

    def input_shape(self, image: NDArray[np.uint8]) -> tuple[int, ...]:
        """Shape of the tensor the model receives for `image`. Call after `detect`."""
        predictor = self._model.predictor
        if predictor is None:
            raise RuntimeError("Call detect() once before input_shape()")
        return tuple(predictor.preprocess([image]).shape)

    def detect(self, image: NDArray[np.uint8]) -> list[Detection]:
        return self.detect_batch([image])[0]

    def detect_batch(
        self, images: Sequence[NDArray[np.uint8]]
    ) -> list[list[Detection]]:
        """Run one model call on several frames and return detections per frame."""
        if not images:
            return []
        results = self._model.predict(
            list(images),
            conf=self._confidence,
            classes=self._class_ids,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        if len(results) != len(images):
            raise RuntimeError(
                f"Detector returned {len(results)} results for {len(images)} images"
            )
        self._last_speed_ms = dict(results[-1].speed)
        return [self._detections_from_result(result) for result in results]

    def _detections_from_result(self, result: object) -> list[Detection]:
        boxes = result.boxes
        if boxes is None:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        return [
            Detection(
                xyxy=(float(x1), float(y1), float(x2), float(y2)),
                confidence=float(confidence),
                class_id=int(class_id),
                class_name=self._names[int(class_id)],
            )
            for (x1, y1, x2, y2), confidence, class_id in zip(
                xyxy, confidences, class_ids, strict=True
            )
        ]
