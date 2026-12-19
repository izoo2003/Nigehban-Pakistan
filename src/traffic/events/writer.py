"""JSONL writer and evidence-frame persistence for traffic events."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

from traffic.events.models import EventType, TrafficEvent


def save_evidence_frame(
    image: NDArray[np.uint8],
    evidence_dir: Path,
    event_type: EventType,
    track_id: int,
    timestamp_s: float,
    incident_key: str = "",
) -> Path:
    """Write an annotated JPEG snapshot for an incident and return its path."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    safe_key = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in incident_key
    ).strip("_")
    suffix = f"_{safe_key}" if safe_key else ""
    filename = f"{event_type.value}_id{track_id}_t{timestamp_s:07.2f}s{suffix}.jpg"
    path = evidence_dir / filename
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write evidence frame: {path}")
    return path


class JsonlEventWriter:
    """Streams `TrafficEvent` records as one UTF-8 JSON object per line."""

    def __init__(self, path: str | Path, *, overwrite: bool = True) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "a"
        self._handle = self._path.open(mode, encoding="utf-8")
        self._count = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def count(self) -> int:
        return self._count

    def write(self, event: TrafficEvent) -> None:
        line = json.dumps(event.to_dict(), sort_keys=True, ensure_ascii=True)
        self._handle.write(line + "\n")
        self._handle.flush()
        self._count += 1

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_jsonl_events(path: str | Path) -> list[TrafficEvent]:
    """Read back all `TrafficEvent` records from a JSONL file."""
    file_path = Path(path)
    events: list[TrafficEvent] = []
    with file_path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            events.append(TrafficEvent.from_dict(json.loads(stripped)))
    return events
