"""Read-only event API. Uses a temp SQLite file; no Redis, model or video."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from traffic.api.app import create_app
from traffic.config import PipelineConfig, load_config
from traffic.events.memory_bus import InMemoryEventBus
from traffic.events.models import EventType, TrafficEvent
from traffic.events.store import SqliteEventStore

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"
MakeEvent = Callable[[int], TrafficEvent]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "events.db"


@pytest.fixture
def config(db_path: Path) -> PipelineConfig:
    loaded = load_config(CONFIG_PATH)
    return replace(
        loaded, event_storage=replace(loaded.event_storage, db_path=db_path)
    )


def _seed(db_path: Path, events: list[TrafficEvent]) -> None:
    with SqliteEventStore(db_path) as store:
        store.add(events)


@pytest.fixture
def client(config: PipelineConfig, db_path: Path, make_event: MakeEvent) -> TestClient:
    crossing = make_event(1)
    later = replace(
        make_event(2),
        emitted_at=datetime(2026, 12, 29, 10, 2, 0, tzinfo=UTC),
        timestamp_s=9.0,
        class_name="car",
        details={"direction": "rightward"},
    )
    other_camera = replace(
        make_event(3),
        camera_id="gate_2",
        run_id="run2",
        event_id="gate_2:run2:line_crossing:3:leftward",
    )
    overspeed = replace(
        make_event(4),
        event_id="cam1:run1:overspeed:4:slow",
        event_type=EventType.OVERSPEED,
        details={"speed_kmh": 71.3},
        emitted_at=datetime(2026, 12, 29, 10, 0, 30, tzinfo=UTC),
    )
    _seed(db_path, [crossing, later, other_camera, overspeed])
    return TestClient(create_app(config, bus=InMemoryEventBus(1000)))


def test_missing_database_is_rejected(config: PipelineConfig) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        create_app(config)


def test_cameras_include_the_configured_camera_and_stored_ids(
    client: TestClient,
) -> None:
    response = client.get("/cameras")
    assert response.status_code == 200
    assert response.json() == {"cameras": ["cctv_main", "cam1", "gate_2"]}


def test_events_are_newest_first(client: TestClient, make_event: MakeEvent) -> None:
    response = client.get("/events")
    assert response.status_code == 200
    body = response.json()
    ids = [event["event_id"] for event in body["events"]]
    assert ids == [
        make_event(2).event_id,
        "cam1:run1:overspeed:4:slow",
        "gate_2:run2:line_crossing:3:leftward",
        make_event(1).event_id,
    ]
    assert body["limit"] == 50
    assert body["offset"] == 0
    assert body["events"][0]["type"] == "line_crossing"


def test_events_can_be_filtered_and_paged(
    client: TestClient, make_event: MakeEvent
) -> None:
    filtered = client.get("/events", params={"camera_id": "cam1", "type": "line_crossing"})
    assert filtered.status_code == 200
    events = filtered.json()["events"]
    assert [event["event_id"] for event in events] == [
        make_event(2).event_id,
        make_event(1).event_id,
    ]

    page = client.get("/events", params={"limit": 1, "offset": 1})
    assert page.status_code == 200
    assert len(page.json()["events"]) == 1
    assert page.json()["limit"] == 1
    assert page.json()["offset"] == 1


def test_one_event_round_trips(client: TestClient, make_event: MakeEvent) -> None:
    event = make_event(1)
    response = client.get(f"/events/{event.event_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["event_id"] == event.event_id
    assert body["camera_id"] == "cam1"
    assert body["class_name"] == "rickshaw"
    assert body["details"]["direction"] == "leftward"


def test_unknown_event_is_404(client: TestClient) -> None:
    response = client.get("/events/missing")
    assert response.status_code == 404


def test_counts_default_to_line_crossings(client: TestClient) -> None:
    response = client.get("/counts")
    assert response.status_code == 200
    body = response.json()
    assert body["clock"] == "emitted_at"
    assert body["type"] == "line_crossing"
    assert body["bucket_seconds"] == 60
    totals = [bucket["total"] for bucket in body["buckets"]]
    assert sum(totals) == 3
    assert 0 in totals  # 10:01 is empty between the 10:00 and 10:02 crossings


def test_counts_can_select_overspeed(client: TestClient) -> None:
    response = client.get("/counts", params={"type": "overspeed"})
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "overspeed"
    assert sum(bucket["total"] for bucket in body["buckets"]) == 1
    assert body["buckets"][0]["by_direction"] == {}


def test_counts_filter_by_run(client: TestClient) -> None:
    response = client.get("/counts", params={"run_id": "run2"})
    assert response.status_code == 200
    assert sum(bucket["total"] for bucket in response.json()["buckets"]) == 1


@pytest.mark.parametrize(
    "params",
    [
        {"type": "not_a_type"},
        {"limit": 0},
        {"limit": 201},
        {"offset": -1},
    ],
)
def test_invalid_event_queries_are_rejected(
    client: TestClient, params: dict[str, object]
) -> None:
    assert client.get("/events", params=params).status_code == 422


def test_invalid_count_queries_are_rejected(client: TestClient) -> None:
    assert client.get("/counts", params={"bucket_seconds": 0}).status_code == 422
    assert client.get("/counts", params={"type": "nope"}).status_code == 422
    backwards = client.get(
        "/counts",
        params={
            "from": "2026-12-29T10:02:00+00:00",
            "to": "2026-12-29T10:00:00+00:00",
        },
    )
    assert backwards.status_code == 422


def test_empty_database_still_lists_the_configured_camera(
    config: PipelineConfig, db_path: Path
) -> None:
    _seed(db_path, [])
    client = TestClient(create_app(config, bus=InMemoryEventBus(1000)))
    assert client.get("/cameras").json() == {"cameras": ["cctv_main"]}
    assert client.get("/events").json()["events"] == []
    assert client.get("/counts").json()["buckets"] == []


def test_dashboard_page_and_ui_config(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "Traffic dashboard" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/ui-config").json() == {
        "camera_id": "cctv_main",
        "recent_event_limit": 50,
        "default_bucket_seconds": 60,
    }


def test_websocket_receives_an_event_published_after_connect(
    config: PipelineConfig, db_path: Path, make_event: MakeEvent
) -> None:
    _seed(db_path, [])
    bus = InMemoryEventBus(1000)
    event = make_event(9)
    with (
        TestClient(create_app(config, bus=bus)) as live_client,
        live_client.websocket_connect("/ws/events") as websocket,
    ):
        status = websocket.receive_json()
        while status.get("kind") == "status" and not status.get("live"):
            status = websocket.receive_json()
        assert status == {"kind": "status", "live": True}
        bus.publish(event)
        payload = websocket.receive_json()
    assert payload["kind"] == "event"
    assert payload["event"]["event_id"] == event.event_id
    assert payload["event"]["class_name"] == "rickshaw"
