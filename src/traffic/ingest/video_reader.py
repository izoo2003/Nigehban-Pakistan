"""Stream frames from a video file one at a time."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class VideoOpenError(OSError):
    """Raised when OpenCV cannot open a video file."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp_s: float
    image: NDArray[np.uint8]


def probe_video(path: str | Path) -> VideoInfo:
    capture = _open(path)
    try:
        return VideoInfo(
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def read_frames_looped(
    path: str | Path,
    stride: int = 1,
    resize_width: int | None = None,
    max_frames: int | None = None,
) -> Iterator[Frame]:
    """Yield frames forever by reopening the file at EOF.

    `index` and `timestamp_s` keep increasing across loops, so trackers and
    speed windows do not see time jump backwards.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    info = probe_video(path)
    loop_frames = max(info.frame_count, 1)
    loop_duration_s = (info.frame_count / info.fps) if info.fps > 0 else 0.0
    kept = 0
    loop = 0
    while max_frames is None or kept < max_frames:
        remaining = None if max_frames is None else max_frames - kept
        produced = 0
        for frame in read_frames(path, stride, resize_width, remaining):
            produced += 1
            kept += 1
            yield Frame(
                frame.index + loop * loop_frames,
                frame.timestamp_s + loop * loop_duration_s,
                frame.image,
            )
            if max_frames is not None and kept >= max_frames:
                return
        if produced == 0:
            return
        loop += 1
        if loop_duration_s <= 0:
            logger.warning("Cannot loop %s: duration is unknown", path)
            return


def read_frames(
    path: str | Path,
    stride: int = 1,
    resize_width: int | None = None,
    max_frames: int | None = None,
) -> Iterator[Frame]:
    """Yield every `stride`-th frame, starting with frame 0.

    `index` and `timestamp_s` refer to the source video, so skipping frames
    does not change the time a frame is reported at.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    capture = _open(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        index = 0
        kept = 0
        while max_frames is None or kept < max_frames:
            if index % stride == 0:
                ok, image = capture.read()
                if not ok:
                    break
                timestamp_s = _timestamp_s(capture, index, fps)
                yield Frame(index, timestamp_s, _resize(image, resize_width))
                kept += 1
            elif not capture.grab():
                break
            index += 1
    finally:
        capture.release()


def _open(path: str | Path) -> cv2.VideoCapture:
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoOpenError(f"OpenCV could not open: {video_path}")
    return capture


def _timestamp_s(capture: cv2.VideoCapture, index: int, fps: float) -> float:
    position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
    if position_ms > 0 or index == 0:
        return position_ms / 1000.0
    if fps > 0:
        return index / fps
    logger.warning("No timestamp or FPS available for frame %d", index)
    return 0.0


def _resize(image: NDArray[np.uint8], width: int | None) -> NDArray[np.uint8]:
    if width is None:
        return image
    height, source_width = image.shape[:2]
    if width == source_width:
        return image
    new_height = max(1, round(height * width / source_width))
    interpolation = cv2.INTER_AREA if width < source_width else cv2.INTER_LINEAR
    return cv2.resize(image, (width, new_height), interpolation=interpolation)
