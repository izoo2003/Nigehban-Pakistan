# Phase 4: Events, API and dashboard
**Time:** about 4 weeks. **Runs on:** your PC, lightweight (no Docker, no Kafka).
**Goal:** video in, live events and stats on a web page.
**Learn:** producer/consumer design, backpressure, idempotency, WebSockets.

## Steps
- **4.1 Event bus.** An `EventBus` interface with in-memory and Redis Streams implementations (Memurai or a free hosted Redis on Windows), so Kafka can replace it later. *Check:* same test suite passes on both.
- **4.2 Producer.** The CV pipeline publishes events. *Check:* events appear while a video is processing.
- **4.3 Consumer and storage.** Idempotent consumer writing to SQLite. *Check:* kill and restart it; no lost or duplicated events.
- **4.4 API.** FastAPI endpoints for cameras, events and time-bucketed counts. *Check:* API tests pass.
- **4.5 Dashboard.** One lightweight page with live events over WebSocket and count charts. *Check:* events show within 2 seconds of being published.
- **4.6 Multiple feeds.** Simulate feeds from looped files, with bounded queues and frame dropping. Start with 2 and raise until the PC saturates. *Check:* CPU, RAM, FPS and lag recorded per feed count.

## Exit criteria
- [ ] One documented command starts the demo
- [ ] Survives a 1-hour run without memory growth
- [ ] Architecture diagram is in the README
