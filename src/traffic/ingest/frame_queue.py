"""Bounded frame queue that drops the oldest item when it is full."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

from traffic.ingest.video_reader import Frame


@dataclass(frozen=True)
class QueuedFrame:
    """One captured frame plus the wall time it entered the queue."""

    frame: Frame
    enqueued_at: float


class FrameQueue:
    """Thread-safe queue with a fixed size. A full queue drops the oldest frame."""

    def __init__(self, maxsize: int) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._maxsize = maxsize
        self._items: deque[QueuedFrame] = deque()
        self._cond = threading.Condition()
        self.dropped = 0
        self._closed = False

    def put(self, item: QueuedFrame) -> None:
        with self._cond:
            if self._closed:
                return
            if len(self._items) >= self._maxsize:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._cond.notify()

    def get(self, timeout: float) -> QueuedFrame | None:
        """Return the next frame, or `None` if none arrives before `timeout`."""
        if timeout < 0:
            raise ValueError(f"timeout must be >= 0, got {timeout}")
        with self._cond:
            if not self._items and not self._closed:
                self._cond.wait(timeout)
            if not self._items:
                return None
            return self._items.popleft()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)
