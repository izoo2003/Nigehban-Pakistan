# Phase 1: Detection and counting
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
- [ ] One command processes a video end to end
- [ ] Count is within 10% of a manual count
- [ ] FPS is recorded in the README
