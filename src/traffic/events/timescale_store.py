"""TimescaleDB storage that keeps each traffic event once."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Self

from traffic.events.models import TrafficEvent

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    emitted_at TIMESTAMPTZ NOT NULL,
    event_type TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    timestamp_s DOUBLE PRECISION NOT NULL,
    frame_index INTEGER NOT NULL,
    evidence_frame TEXT,
    details JSONB NOT NULL,
    PRIMARY KEY (event_id, emitted_at)
)
"""

_INSERT = """
INSERT INTO events (
    event_id, camera_id, run_id, emitted_at, event_type, track_id,
    class_name, timestamp_s, frame_index, evidence_frame, details
)
SELECT %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
WHERE NOT EXISTS (SELECT 1 FROM events WHERE event_id = %s)
RETURNING event_id
"""


class TimescaleEventStore:
    """Writes events to one Timescale hypertable. Adding the same event again is harmless."""

    def __init__(self, url: str, *, readonly: bool = False) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("psycopg is not installed") from exc
        self._readonly = readonly
        self._url = url
        try:
            self._connection = psycopg.connect(url, autocommit=False)
        except psycopg.Error as exc:
            raise FileNotFoundError(f"Event database not found: {url}") from exc
        try:
            if readonly:
                with self._connection.cursor() as cursor:
                    cursor.execute("SELECT 1 FROM events LIMIT 1")
                self._connection.rollback()
            else:
                with self._connection.cursor() as cursor:
                    cursor.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")
                    cursor.execute(_CREATE_TABLE)
                    cursor.execute(
                        "SELECT create_hypertable('events', 'emitted_at', "
                        "if_not_exists => TRUE)"
                    )
                self._connection.commit()
        except psycopg.Error as exc:
            self._connection.close()
            raise RuntimeError(f"TimescaleDB setup failed: {exc}") from exc

    def add(self, events: Sequence[TrafficEvent]) -> int:
        """Save all events or none, and return how many were not stored before."""
        if self._readonly:
            raise RuntimeError("Cannot write to a read-only event store")
        inserted = 0
        try:
            with self._connection.cursor() as cursor:
                for event in events:
                    cursor.execute(_INSERT, (*_to_row(event), event.event_id))
                    if cursor.fetchone() is not None:
                        inserted += 1
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise
        return inserted

    def list_camera_ids(self) -> list[str]:
        with self._connection.cursor() as cursor:
            cursor.execute(
                "SELECT DISTINCT camera_id FROM events ORDER BY camera_id"
            )
            rows = cursor.fetchall()
        self._connection.rollback()
        return [str(row[0]) for row in rows]

    def get_event(self, event_id: str) -> TrafficEvent | None:
        with self._connection.cursor() as cursor:
            cursor.execute("SELECT * FROM events WHERE event_id = %s", (event_id,))
            row = cursor.fetchone()
            columns = [column.name for column in cursor.description or ()]
        self._connection.rollback()
        return None if row is None else _from_row(columns, row)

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
            sql += " LIMIT %s OFFSET %s"
            params.extend([limit, offset])
        elif offset:
            sql += " OFFSET %s"
            params.append(offset)
        with self._connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            columns = [column.name for column in cursor.description or ()]
        self._connection.rollback()
        return [_from_row(columns, row) for row in rows]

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


def _to_row(event: TrafficEvent) -> tuple[Any, ...]:
    return (
        event.event_id,
        event.camera_id,
        event.run_id,
        _as_utc(event.emitted_at),
        event.event_type.value,
        event.track_id,
        event.class_name,
        event.timestamp_s,
        event.frame_index,
        event.evidence_frame,
        json.dumps(event.details, sort_keys=True),
    )


def _from_row(columns: Sequence[str], row: Sequence[Any]) -> TrafficEvent:
    data = dict(zip(columns, row, strict=True))
    details = data["details"]
    if isinstance(details, str):
        details = json.loads(details)
    emitted = data["emitted_at"]
    if isinstance(emitted, datetime):
        emitted_text = _as_utc(emitted).isoformat(timespec="microseconds")
    else:
        emitted_text = str(emitted)
    return TrafficEvent.from_dict(
        {
            "event_id": data["event_id"],
            "camera_id": data["camera_id"],
            "run_id": data["run_id"],
            "emitted_at": emitted_text,
            "type": data["event_type"],
            "track_id": data["track_id"],
            "class_name": data["class_name"],
            "timestamp_s": data["timestamp_s"],
            "frame_index": data["frame_index"],
            "evidence_frame": data["evidence_frame"],
            "details": details,
        }
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _event_filters(
    *,
    camera_id: str | None,
    run_id: str | None,
    event_type: str | None,
    emitted_from: datetime | None,
    emitted_to: datetime | None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if camera_id is not None:
        clauses.append("camera_id = %s")
        params.append(camera_id)
    if run_id is not None:
        clauses.append("run_id = %s")
        params.append(run_id)
    if event_type is not None:
        clauses.append("event_type = %s")
        params.append(event_type)
    if emitted_from is not None:
        clauses.append("emitted_at >= %s")
        params.append(_as_utc(emitted_from))
    if emitted_to is not None:
        clauses.append("emitted_at <= %s")
        params.append(_as_utc(emitted_to))
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params
