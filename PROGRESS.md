# Progress

Current phase: 1
Current step: 1.6 done (phase exit not met)

## Checklist
- [ ] Phase 1: Detection and counting (1.1 to 1.6)
- [ ] Phase 2: Speed and wrong-way detection (2.1 to 2.5)
- [ ] Phase 3: Fine-tune on local traffic (3.1 to 3.5)
- [ ] Phase 4: Events, API and dashboard (4.1 to 4.6)
- [ ] Phase 5: Scaling and benchmarks (5.1 to 5.5)

## Log
<!-- date | step | what was done | check result -->
2026-12-17 | 1.1 | venv, folders, pinned pyyaml/pytest/ruff, git init | Python 3.12.10, PyYAML 6.0.5, pytest 2 passed, ruff clean
2026-12-17 | 1.2 | YAML-driven frame reader with stride and resize, OpenCV 5.1.0 | traffic.mp4 1280x720 @ 30.00 FPS, 27004 frames reported; stride 2 kept 13501 at 960x540, last timestamp 900.00 s, 116.14 s elapsed; pytest 20 passed, ruff clean
2026-12-17 | 1.3 | YOLO26n detector (CPU PyTorch 2.14.1, Ultralytics 8.4.244), classes car/motorcycle/bus/truck, 10 annotated frames in outputs/detections; docs switched from YOLO11n to YOLO26n | 10 frames saved, 62 detections; boxes sensible on cars, buses, motorcycles; rickshaws/Qingqis missed or labelled truck/motorcycle (expected until phase 3); PyTorch inference 57-69 ms per 960x540 frame at imgsz 640 after a 264 ms first call; pytest 41 passed, ruff clean. Note: clip is a multi-location handheld compilation, not a fixed camera
2026-12-17 | 1.3 re-check | Switched configs/pipeline.yaml to data/traffic stable.mp4 (fixed CCTV view, 1280x720 @ 30 FPS, 30593 frames, about 17 min) | 10 frames saved, 24 detections; background identical across samples; inference 57-81 ms after a 530 ms first call. Old samples kept in outputs/detections_compilation_clip
2026-12-17 | 1.4 | OpenVINO 2026.5.1 FP32 export (models/yolo26n_openvino_model, 9.6 MB, static 640x640); benchmark script times both backends on the same 200 pre-read 960x540 frames after 10 warmup, plus IoU box matching | Run 1: PyTorch 61.1 ms mean / 16.4 FPS (input 384x640), OpenVINO 50.9 ms / 19.7 FPS (input 640x640), 1.20x. Run 2: PyTorch 62.4 ms / 16.0 FPS, OpenVINO 55.8 ms / 17.9 FPS, 1.12x. OpenVINO first call 2.0-3.0 s (graph compile) vs PyTorch 0.3 s. Agreement at IoU 0.5: 98.3% of PyTorch boxes found, 95.3% of OpenVINO boxes confirmed, mean matched IoU 0.993. pytest 69 passed, ruff clean
2026-12-17 | 1.5 | ByteTrack via trackers 2.7.1 + supervision 0.34.0 (sv.ByteTrack no longer in supervision; venv +280 MB), VehicleTracker fed real timestamps, TrackStats, ID-coloured drawing, scripts/track_video.py writes outputs/tracking/tracked_stride{N}.mp4 for the first 120 s | Thresholds high/activation 0.5/0.4, lost 1 s: stride 1 = 119 IDs, 63% under 1 s; stride 2 = 99 IDs, 59%; stride 3 = 97 IDs, 60% -> stride makes little difference, kept 2. Cause is detector confidence flicker and occlusion (pole, tree), not frame skip. Found trackers only lets first-pass boxes start tracks (activation below high is a no-op); config now enforces activation >= high. Final (stride 2, high 0.4, activation 0.4, lost 2 s): 86% of 3455 detections carry an ID (was 74%), 117 IDs, 55% under 1 s, parked van holds one ID 0-28 s. Visual check: motorcycle #16 keeps its ID crossing the near lane 20.0-22.5 s including behind the tree. 11.7 FPS end to end at stride 2 (PyTorch). pytest 104 passed, ruff clean
2026-12-17 | 1.6 | Counting line as fractions of the frame (far side to near side, between the pole and the tree). A track counts when its bottom-center crosses that segment; class is the label it has had most often; each ID once per direction. scripts/count_video.py | pytest 128 passed, ruff clean. First 60 s, stride 2: 900 frames in 76.1 s, 11.8 FPS. System: leftward bus 1, motorcycle 9, truck 5; rightward car 2, motorcycle 13, truck 2; 32 events. Manual passages of the same line: 29 (rightward car 2, motorcycle 13, truck 1, rickshaw 1; leftward car 2, motorcycle 7, truck 1, rickshaw 2). System is 3 high: #17 and #38 reversed within 0.4 s, and the red/white van was counted twice after an ID switch (#20 bus, then #1 truck). Rickshaws and that van are also labelled truck, bus, or motorcycle. 32 vs 29 is about 10% high, so the phase exit is not met
