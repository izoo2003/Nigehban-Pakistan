# Phase 2: Speed and wrong-way detection
**Time:** about 3 weeks. **Runs on:** your PC, recorded video.
**Goal:** estimate vehicle speed and flag vehicles going against traffic.
**Learn:** homography, perspective, smoothing noisy signals, false positives.

## Steps
- **2.1 Calibration.** Tool to click 4 road points and enter real-world distances. *Check:* a known distance is measured within 10%.
- **2.2 Projection.** Map each box's bottom-center to road coordinates. *Check:* unit tests plus a top-down debug plot.
- **2.3 Speed.** Per-track speed over a time window, using source timestamps so frame skipping does not distort it. *Check:* compared against 5 hand-timed vehicles.
- **2.4 Wrong way.** Lane polygons with allowed directions; flag only after N consistent frames. *Check:* tests with synthetic tracks, including a stationary vehicle.
- **2.5 Event objects.** Typed events (type, track id, time, evidence frame) written to JSONL. *Check:* one event per incident, no duplicates.

## Exit criteria
- [ ] Median speed error measured and written in the README
- [ ] Wrong-way precision and recall measured on labelled clips
- [ ] All geometry tests pass without a model
