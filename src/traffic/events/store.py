"""SQLite storage that keeps each traffic event once."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from traffic.events.models import TrafficEvent

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY NOT NULL,
    camera_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    emitted_at TEXT NOT NULL,
    event_type TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    timestamp_s REAL NOT NULL,
    frame_index INTEGER NOT NULL,
    evidence_frame TEXT,
    details TEXT NOT NULL
)
"""

# DO NOTHING applies only to a repeated event_id. INSERT OR IGNORE would also hide
# other problems, such as a missing value.
_INSERT = """
INSERT INTO events (
    event_id, camera_id, run_id, emitted_at, event_type, track_id,
    class_name, timestamp_s, frame_index, evidence_frame, details
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(event_id) DO NOTHING
"""


class SqliteEventStore:
    """Writes events to one SQLite file. Adding the same event again is harmless."""

    def __init__(self, path: str | Path, *, readonly: bool = False) -> None:
        db_path = Path(path)
        self._readonly = readonly
        if readonly:
            if not db_path.is_file():
                raise FileNotFoundError(f"Event database not found: {db_path}")
            # Read-only URI so the API cannot create or change the file.
            uri = db_path.resolve().as_uri() + "?mode=ro"
            # FastAPI may open the store on one worker thread and use or close
            # it on another. SQLite's default same-thread check then raises.
            self._connection = sqlite3.connect(
                uri, uri=True, check_same_thread=False
            )
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        try:
            if not readonly:
                # WAL lets other processes read while this one writes.
                self._connection.execute("PRAGMA journal_mode = WAL")
                # FULL syncs every commit to disk, so an event is safe before it is acked.
                self._connection.execute("PRAGMA synchronous = FULL")
                with self._connection:
                    self._connection.execute(_CREATE_TABLE)
        except sqlite3.Error:
            self._connection.close()
            raise

    def add(self, events: Sequence[TrafficEvent]) -> int:
        """Save all events or none, and return how many were not stored before.

        The events are committed when this returns.
        """
        if self._readonly:
            raise sqlite3.OperationalError("Cannot write to a read-only event store")
        with self._connection:  # commits on success, rolls back on any exception
            cursor = self._connection.executemany(_INSERT, [_to_row(e) for e in events])
        return max(cursor.rowcount, 0)

    def list_camera_ids(self) -> list[str]:
        """Return distinct camera IDs already stored, in name order."""
        rows = self._connection.execute(
            "SELECT DISTINCT camera_id FROM events ORDER BY camera_id"
        ).fetchall()
        return [str(row["camera_id"]) for row in rows]

    def get_event(self, event_id: str) -> TrafficEvent | None:
        """Return one event, or `None` if it is not stored."""
        row = self._connection.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        ).fetchone()
        return None if row is None else _from_row(row)

    def list_events(
        self,
        *,
        camera_id: str | None = None,
        run_id: str | None = None,
        event_type: str | None = None,
        emitted_from: datetime | None = None,
        emitted_to: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[TrafficEvent]:
        """Return matching events. Newest first unless `newest_first` is false."""
        where, params = _event_filters(
            camera_id=camera_id,
            run_id=run_id,
            event_type=event_type,
            emitted_from=emitted_from,
            emitted_to=emitted_to,
        )
        order = "DESC" if newest_first else "ASC"
        sql = (
            f"SELECT * FROM events{where} "
            f"ORDER BY emitted_at {order}, event_id {order}"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        rows = self._connection.execute(sql, params).fetchall()
        return [_from_row(row) for row in rows]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _to_row(event: TrafficEvent) -> tuple[str | int | float | None, ...]:
    return (
        event.event_id,
        event.camera_id,
        event.run_id,
        _emitted_text(event.emitted_at),
        event.event_type.value,
        event.track_id,
        event.class_name,
        event.timestamp_s,
        event.frame_index,
        event.evidence_frame,
        json.dumps(event.details, sort_keys=True),
    )


def _from_row(row: sqlite3.Row) -> TrafficEvent:
    return TrafficEvent.from_dict(
        {
            **dict(row),
            "type": row["event_type"],
            "details": json.loads(row["details"]),
        }
    )


def _emitted_text(value: datetime) -> str:
    # One timezone and a fixed width, so sorting the text sorts by time.
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _event_filters(
    *,
    camera_id: str | None,
    run_id: str | None,
    event_type: str | None,
    emitted_from: datetime | None,
    emitted_to: datetime | None,
) -> tuple[str, list[str | int]]:
    clauses: list[str] = []
    params: list[str | int] = []
    if camera_id is not None:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(run_id)
    if event_type is not None:
        clauses.append("event_type = ?")
        params.append(event_type)
    if emitted_from is not None:
        clauses.append("emitted_at >= ?")
        params.append(_emitted_text(emitted_from))
    if emitted_to is not None:
        clauses.append("emitted_at <= ?")
        params.append(_emitted_text(emitted_to))
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params
