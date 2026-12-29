# Phase 4: Events, API and dashboard
**Time:** about 4 weeks. **Runs on:** your PC, lightweight (no Docker, no Kafka).
**Goal:** video in, live events and stats on a web page.
**Learn:** producer/consumer design, backpressure, idempotency, WebSockets.

## Steps
- **4.1 Event bus.** An `EventBus` interface with in-memory and Redis Streams implementations (Memurai or a free hosted Redis on Windows), so Kafka can replace it later. *Check:* same test suite passes on both.
  - **Done:** `EventBus` in `src/traffic/events/bus.py`, with `memory_bus.py`, `redis_bus.py` and `bus_factory.py`. Redis is Memurai Developer 4.1.2, local only, capped at 256 MB.
  - **Measured (2026-12-29):** `tests/test_event_bus.py` 36 passed, 0 skipped (16 shared tests on each bus). Full suite 284 passed, ruff clean.
- **4.2 Producer.** The CV pipeline publishes events. *Check:* events appear while a video is processing.
  - **Done:** `scripts/analyze_video.py` publishes through `EventPublisher` (`src/traffic/events/publisher.py`). Event IDs include the camera and run. `scripts/watch_events.py` prints events live.
  - **Measured (2026-12-29):** 51 events arrived during a 60 s clip, 0 to 3 ms after creation, 0.015 to 0.048 s publishing per run. Two runs shared 0 IDs. With the server killed mid-run, all 51 events were in JSONL and 31 were reported unpublished. Full suite 302 passed, ruff clean.
- **4.3 Consumer and storage.** Idempotent consumer writing to SQLite. *Check:* kill and restart it; no lost or duplicated events.
  - **Done:** `scripts/store_events.py` runs `EventConsumer` (`src/traffic/events/consumer.py`), which commits to `SqliteEventStore` (`src/traffic/events/store.py`) before it acknowledges. Memurai now runs with `appendonly yes`.
  - **Measured (2026-12-29):** 2000 events with the process killed 4 times: exactly 2000 rows, 0 pending. Live 60 s run with the consumer killed after 15 events and off for 13 s: SQLite equal to `events.jsonl` (51 events, same order), 0 pending. Full suite 333 passed, ruff clean.
- **4.4 API.** FastAPI endpoints for cameras, events and time-bucketed counts. *Check:* API tests pass.
  - **Done:** Read-only FastAPI in `src/traffic/api/app.py`, served by `scripts/serve_api.py`. Endpoints: `GET /cameras`, `GET /events`, `GET /events/{event_id}`, `GET /counts`. Counts bucket `line_crossing` events by `emitted_at` (UTC). The API never writes SQLite and does not load a model.
  - **Measured (2026-12-29):** `tests/test_api.py` and `tests/test_counts.py` passed. Full suite 370 passed, ruff clean. Live smoke on `data/events.db`: `/cameras` listed `cctv_main`; `/counts` reported 102 line crossings.
- **4.5 Dashboard.** One lightweight page with live events over WebSocket and count charts. *Check:* events show within 2 seconds of being published.
  - **Done:** `scripts/serve_api.py` serves the page at `/`. Live events come from Redis group `dashboard` over `WS /ws/events`. Count charts read `GET /counts` from SQLite. REST stays read-only.
  - **Measured (2026-12-29):** A published event reached the WebSocket in 18.3 ms and the open page in 19 ms. Full suite 385 passed, ruff clean.
- **4.6 Multiple feeds.** Simulate feeds from looped files, with bounded queues and frame dropping. Start with 2 and raise until the PC saturates. *Check:* CPU, RAM, FPS and lag recorded per feed count.
  - **Done:** `scripts/run_feeds.py` loops the configured video into bounded queues and runs one shared detector. A full queue drops the oldest frame. Each feed keeps its own tracker and camera ID.
  - **Measured (2026-12-29):** 2 feeds already saturated. 508 frames in 30.1 s, 16.9 FPS, mean lag 0.162 s, max lag 0.460 s, 390 drops, CPU 91.3%, RAM 513 MB, 29 events from `cam_1` and `cam_2`. Full suite 412 passed, ruff clean.

## Exit criteria
- [ ] One documented command starts the demo
- [ ] Survives a 1-hour run without memory growth
- [ ] Architecture diagram is in the README
