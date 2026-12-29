"""Reader tests on a small synthetic video, so no real clip is needed."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from traffic.ingest.video_reader import probe_video, read_frames, read_frames_looped

FRAME_COUNT = 30
WIDTH = 64
HEIGHT = 48
FPS = 10.0


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT)
    )
    assert writer.isOpened()
    for value in range(FRAME_COUNT):
        writer.write(np.full((HEIGHT, WIDTH, 3), value * 8, dtype=np.uint8))
    writer.release()
    return path


def test_probe_reports_size_and_fps(synthetic_video: Path) -> None:
    info = probe_video(synthetic_video)
    assert (info.width, info.height) == (WIDTH, HEIGHT)
    assert info.fps == pytest.approx(FPS)
    assert info.frame_count == FRAME_COUNT


def test_stride_one_returns_every_frame(synthetic_video: Path) -> None:
    frames = list(read_frames(synthetic_video))
    assert [frame.index for frame in frames] == list(range(FRAME_COUNT))


def test_stride_skips_frames_and_keeps_source_time(synthetic_video: Path) -> None:
    frames = list(read_frames(synthetic_video, stride=3))
    assert [frame.index for frame in frames] == list(range(0, FRAME_COUNT, 3))
    timestamps = [frame.timestamp_s for frame in frames]
    assert timestamps == sorted(timestamps)
    assert timestamps[1] == pytest.approx(3 / FPS, abs=0.05)


def test_resize_keeps_aspect_ratio(synthetic_video: Path) -> None:
    frame = next(read_frames(synthetic_video, resize_width=32))
    assert frame.image.shape[:2] == (24, 32)


def test_max_frames_stops_early(synthetic_video: Path) -> None:
    frames = list(read_frames(synthetic_video, stride=2, max_frames=4))
    assert [frame.index for frame in frames] == [0, 2, 4, 6]


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(read_frames(tmp_path / "missing.mp4"))


def test_invalid_stride_raises(synthetic_video: Path) -> None:
    with pytest.raises(ValueError):
        list(read_frames(synthetic_video, stride=0))


def test_looped_reader_keeps_time_moving_forward(synthetic_video: Path) -> None:
    frames = list(read_frames_looped(synthetic_video, max_frames=FRAME_COUNT + 5))
    assert len(frames) == FRAME_COUNT + 5
    timestamps = [frame.timestamp_s for frame in frames]
    indexes = [frame.index for frame in frames]
    assert timestamps == sorted(timestamps)
    assert indexes == sorted(indexes)
    assert indexes[FRAME_COUNT] == FRAME_COUNT
    assert timestamps[FRAME_COUNT] == pytest.approx(FRAME_COUNT / FPS, abs=0.05)
    assert timestamps[-1] > timestamps[FRAME_COUNT - 1]


def test_looped_reader_rejects_bad_stride(synthetic_video: Path) -> None:
    with pytest.raises(ValueError, match="stride"):
        next(read_frames_looped(synthetic_video, stride=0))
