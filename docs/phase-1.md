# Phase 1: Detection and counting

**Status:** complete (2026-12-19 exit met; counting cooldown fix).

**Time:** about 2 weeks. **Runs on:** your PC.

**Goal:** give it a traffic video, get back an annotated video and a count per vehicle type.

**Learn:** frames, bounding boxes, confidence, NMS, why tracking is needed to count.

## Steps

- **1.1 Setup.** venv, folders, requirements, .gitignore, git init. *Check:* all imports succeed.
- **1.2 Read video.** Frame reader with frame skipping and resizing, driven by YAML. *Check:* logs resolution, FPS and frames read for a sample clip.
- **1.3 Detect.** YOLO26n, classes car, motorcycle, bus, truck. *Check:* 10 saved frames with sensible boxes.
- **1.4 OpenVINO.** Export the model and compare with PyTorch. *Check:* measured FPS for both on this PC.
- **1.5 Track.** Add ByteTrack and draw IDs. Tune frame skip if IDs break. *Check:* a vehicle keeps its ID while crossing the view.
- **1.6 Count.** Configurable counting line, per-class and per-direction counts. *Check:* unit tests pass, and the count is compared with a manual count on a 1-minute clip.

## Exit criteria

- [x] One command processes a video end to end — `python scripts/count_video.py`.
- [x] Count is within 10% of a manual count — 29 vs 29 manual (0% error) with `recount_cooldown_seconds: 1.0` (2026-12-19).
- [x] FPS is recorded in the README — counting pipeline **12.0 FPS** on the development PC (60 s clip).

Details and numbers: [README.md](../README.md), log: [PROGRESS.md](../PROGRESS.md).