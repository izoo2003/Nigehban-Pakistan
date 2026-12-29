"""Bounded queue rules. Fake frames only; no video file."""

from __future__ import annotations

import numpy as np
import pytest

from traffic.ingest.frame_queue import FrameQueue, QueuedFrame
from traffic.ingest.video_reader import Frame


def _item(index: int) -> QueuedFrame:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    return QueuedFrame(Frame(index, float(index), image), enqueued_at=float(index))


def test_full_queue_drops_the_oldest_frame() -> None:
    queue = FrameQueue(2)
    queue.put(_item(1))
    queue.put(_item(2))
    queue.put(_item(3))
    assert queue.dropped == 1
    first = queue.get(0)
    second = queue.get(0)
    assert first is not None and first.frame.index == 2
    assert second is not None and second.frame.index == 3
    assert queue.get(0) is None


def test_get_returns_none_when_empty() -> None:
    queue = FrameQueue(1)
    assert queue.get(0) is None


def test_closed_queue_ignores_new_frames() -> None:
    queue = FrameQueue(2)
    queue.close()
    queue.put(_item(1))
    assert queue.get(0) is None
    assert len(queue) == 0


def test_maxsize_must_be_positive() -> None:
    with pytest.raises(ValueError, match="maxsize"):
        FrameQueue(0)
