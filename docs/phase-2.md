# Phase 2: Speed and wrong-way detection

**Status:** complete (2026-12-19). **Next:** Phase 3 when the user says "start phase 3".

**Time:** about 3 weeks. **Runs on:** your PC, recorded video.

**Goal:** estimate vehicle speed and flag vehicles going against traffic.

**Learn:** homography, perspective, smoothing noisy signals, false positives.

## Steps

- **2.1 Calibration.** Tool to click 4 road points and enter real-world distances. *Check:* a known distance is measured within 10%.
  - **Done:** `src/traffic/analytics/homography.py`, `scripts/calibrate_road.py` (interactive `--save`, headless `--verify-only`), `calibration` in `configs/pipeline.yaml` (6 m × 7 m road quad, normalized corners).
  - **Measured (2026-12-19):** HiAce rear width on frame 0: **1.79 m** vs **1.88 m** expected (**4.65%** error). Overlay: `outputs/calibration/calibration_check.jpg`.

- **2.2 Projection.** Map each box's bottom-center to road coordinates. *Check:* unit tests plus a top-down debug plot.
  - **Done:** `src/traffic/analytics/topdown.py`, `scripts/project_debug.py`; bottom-center via `anchor()` in `src/traffic/analytics/line.py`.
  - **Measured:** `tests/test_homography.py`, `tests/test_topdown.py`; 25 s debug plot `outputs/projection/topdown_tracks.png`.

- **2.3 Speed.** Per-track speed over a time window, using source timestamps so frame skipping does not distort it. *Check:* compared against 5 hand-timed vehicles.
  - **Done:** `src/traffic/analytics/speed.py`, `configs/eval_speed.yaml`, `scripts/evaluate_speed.py`.
  - **Measured (2026-12-19):** 5 vehicles hand-timed on the 1 m road grid — **median absolute error 4.88 km/h** (median relative **18.4%**). Stride-invariance covered in `tests/test_speed.py`.

- **2.4 Wrong way.** Lane polygons with allowed directions; flag only after N consistent frames. *Check:* tests with synthetic tracks, including a stationary vehicle.
  - **Done:** `src/traffic/analytics/wrong_way.py`, `wrong_way` lanes in `configs/pipeline.yaml`, `configs/eval_wrong_way.yaml`, `scripts/evaluate_wrong_way.py`.
  - **Measured:** `tests/test_wrong_way.py` (stationary jitter never flagged). Labelled 60 s clip: **precision 100.0%**, **recall 87.5%** (TP=7, FP=0, FN=1).

- **2.5 Event objects.** Typed events (type, track id, time, evidence frame) written to JSONL. *Check:* one event per incident, no duplicates.
  - **Done:** `src/traffic/events/models.py`, `recorder.py`, `writer.py`; overlays in `src/traffic/analytics/draw.py`; `scripts/analyze_video.py`.
  - **Measured (2026-12-19):** 60 s run — **37** events, **37** unique IDs, **8** evidence JPEGs under `outputs/phase2/`.

## Exit criteria

- [x] Median speed error measured and written in the README — **4.88 km/h** median absolute (**18.4%** median relative), 5 vehicles in `configs/eval_speed.yaml`.
- [x] Wrong-way precision and recall measured on labelled clips — **100.0%** precision, **87.5%** recall on 60 s clip in `configs/eval_wrong_way.yaml`.
- [x] All geometry tests pass without a model — **191** pytest tests (homography, top-down, speed, wrong-way, events, counting, line geometry); no YOLO or video in those tests.

## One-command check (end-to-end)

From the repo root with the venv active:

```powershell
python scripts/analyze_video.py --seconds 60
python -m pytest -q
```

Full measured commands, config keys, and limitations: see [README.md](../README.md) (sections *How to run Phase 2*, *Configuration*, *Known limitations*).