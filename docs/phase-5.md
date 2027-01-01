# Phase 5: Scaling and benchmarks
**Time:** 6+ weeks. **Runs on:** rented Linux GPU, switched on only when needed.
**Goal:** prove how far the system scales, with real numbers.
**Learn:** profiling, batching, TensorRT, Kafka, TimescaleDB, cost per stream.

## Steps
- **5.1 Profile.** Time each stage: decode, inference, tracking, events, storage. *Check:* bottleneck identified with evidence.
  - **Done:** `python scripts/profile_pipeline.py` runs the live analysis path on this PC and writes `outputs/phase5/profile_report.md`. It uses stream `traffic:profile` and SQLite `outputs/phase5/profile_events.db`, so the demo stream and `data/events.db` stay untouched. Draw and MP4 write are timed as extra rows.
  - **Measured (2026-12-31):** 60 s of `data/traffic stable.mp4`, stride 2, local OpenVINO weights. 900 frames in 181.8 s (5.0 FPS). After 10 warmup frames, mean ms per frame: decode 30.55, **inference 148.84 (75.1%)**, tracking 2.00, events 0.27, storage 2.49, draw 7.50, video_write 6.57. Inference p50 87.34 ms, p95 439.72 ms. 51 events published and stored. Bottleneck: inference. Full suite 453 passed, ruff clean.
- **5.2 GPU inference.** TensorRT FP16 with cross-stream batching. Set a spending cap before renting. *Check:* throughput and accuracy vs phase 3 model.
  - **Spending cap:** $0. Free Colab GPU only.
  - **Local tooling:** `scripts/export_tensorrt.py`, `scripts/benchmark_tensorrt.py`, `scripts/prepare_tensorrt_pack.py`, `notebooks/phase5_tensorrt_colab.ipynb`, `docs/colab_tensorrt.md`. Local demo stays on OpenVINO CPU. TensorRT scripts exit on this PC because CUDA is missing.
  - **Measured locally (2026-12-31):** pytest 477 passed, ruff clean. `export_tensorrt.py` and `benchmark_tensorrt.py` both exited 1 with the no-CUDA message. Pack: `outputs/phase5/colab_pack.zip` 254.0 MB.
  - **Done:** free Colab Tesla T4 built `models/yolo26n_local_fp16.engine` from `models/yolo26n_local.pt`. Throughput and accuracy reports are in `outputs/phase5/phase5_tensorrt/`. The local demo stays on OpenVINO CPU.
  - **Measured (2026-12-31):** GPU Tesla T4. 200 timed frames after 10 warmup, stride 2, imgsz 640. `.pt` batch 1: mean **12.01 ms**, p95 13.13 ms, **83.2 images/s**. TensorRT FP16 batch 1: mean **5.51 ms**, p95 6.19 ms, **181.2 images/s**. Batch 2: 7.47 ms, **267.5 images/s**. Batch 4: mean 94.79 ms, p50 16.12 ms, p95 21.72 ms, 42.2 images/s. Batch 8: 27.17 ms, p95 32.07 ms, **294.4 images/s**. Frozen test set: 90 images in 3.07 s, mAP@0.50 present **0.3424** vs Phase 3 **0.3423**. Engine 8.4 MB.
- **5.3 Kafka and TimescaleDB.** New implementations behind the existing interfaces. *Check:* existing tests pass on the new backends.
  - **Spending cap:** $0. Free Colab CPU only. This PC must not host Kafka or TimescaleDB.
  - **Local tooling:** `KafkaEventBus`, `TimescaleEventStore`, `scripts/prepare_backends_pack.py`, `notebooks/phase5_backends_colab.ipynb`, `docs/colab_backends.md`. Local demo stays on Redis and SQLite.
  - **Measured locally (2026-12-31):** pytest 478 passed, 30 skipped, ruff clean. Kafka and Timescale tests skip here because the servers are not running. `python scripts/check_backends.py` exits 1. Pack: `outputs/phase5/backends_pack.zip` 0.2 MB.
  - **Done:** free Colab CPU re-ran the shared tests after the Kafka pending-drop fix. Report: `outputs/phase5/backends_report.md`. Local demo stays on Redis and SQLite.
  - **Measured on free Colab CPU (2026-12-31):** first passing setup run was 1 failed, 74 passed, 22 skipped. After Kafka `read_pending` matched Redis and memory, the re-run was **75 passed, 22 skipped** in 48.01 s, exit 0. The 22 skips are Redis tests. Kafka and Timescale tests ran, including `test_dropped_pending_events_are_logged_and_cleared[kafka]`.
- **5.4 Load test.** 10, 25, 50, 100 simulated feeds, adding workers as needed. Evaluate Triton or DeepStream only if the profile justifies it. *Check:* p95 latency, dropped frames and GPU use for each level.
  - **Spending cap:** $0. Free Colab GPU only.
  - **Local tooling:** `scripts/run_load_test.py`, `scripts/prepare_load_test_pack.py`, `notebooks/phase5_load_test_colab.ipynb`, `docs/colab_load_test.md`. Starts at 1 worker and adds a worker only when a level is behind and mean GPU use is below 70%. Each worker decodes the clip once and copies frames to its feeds. TensorRT calls are padded to batch 8. Local demo stays on OpenVINO CPU.
  - **Colab T4 first run (2026-12-31):** 10 feeds / 1 worker: 0.69 FPS, p95 lag 30.503 s, drop ratio 0.989, GPU mean 0.4%. 25/50/100 feeds also stayed near 0% GPU with drop ratios above 0.97. That run decoded the clip once per feed and left the T4 idle, so it is not a TensorRT scale result.
  - **Fix (2026-12-31):** shared decode per worker, batch-8 warmup and padding, FPS from the consume window. pytest 515 passed, 30 skipped, ruff clean. Pack rebuilt: `outputs/phase5/load_test_pack.zip` 192.0 MB.
  - **Done:** free Colab Tesla T4 re-ran the load test. Report: `outputs/phase5/load_test_report.md`. Triton and DeepStream were not added: GPU mean stayed 15.8-24.5%, so the GPU was not the bottleneck. Local demo stays on OpenVINO CPU.
  - **Measured (2027-01-01):** Tesla T4, 30 s per level. 10 feeds / 1 worker: **125.87 FPS**, p95 lag **0.149 s**, 721 drops, drop ratio **0.160**, GPU mean **22.6%** (p95 32.6%). 25 feeds / 1 worker: 181.69 FPS, p95 0.182 s, drop ratio 0.514, GPU mean 24.5%, then retried with 2 workers: 128.04 FPS, p95 0.313 s, drop ratio 0.652, GPU mean 17.0%. 50 feeds / 2 workers: 124.95 FPS, p95 0.311 s, drop ratio 0.804, GPU mean 17.2%. 100 feeds / 2 workers: 126.45 FPS, p95 0.395 s, drop ratio 0.870, GPU mean 15.8%. All p95 lags stayed under 2.0 s. 10 feeds is the last level under the 0.5 drop-ratio limit. The check is met: p95 latency, dropped frames, and GPU use are recorded for 10, 25, 50 and 100 feeds.
- **5.5 Write-up.** README, benchmark charts, cost per 100 feeds, 2-minute demo video with faces and plates blurred. *Check:* a stranger can reproduce the small demo from the README.
  - **Done:** `README.md` has a reproduce-the-demo section, the Phase 5 benchmark table, the `$0` cost note, chart paths, and known limitations. `python scripts/write_phase5_charts.py` wrote SVG charts from the measured reports. `python scripts/make_demo_video.py` wrote `outputs/phase5/demo_2min.mp4` with YuNet faces and a YOLO plate detector. Hugging Face returned 401 for the planned YOLO26n plate weights, so the clip uses `models/license_plate_detector.pt`.
  - **Measured (2027-01-01):** pytest 545 passed, 30 skipped, ruff clean. Charts: healthy 10 feeds, 100 feeds need 10 T4s, measured spend $0. Demo: 1800 frames, 390 face boxes, 460 plate boxes. `python scripts/start_demo.py`: `GET /` 200 Traffic dashboard, `GET /cameras` 200 `cctv_main`, port 8000 closed after stop. Colab runtimes were already disconnected.

## Exit criteria
- [x] Benchmark table with hardware, settings and measured numbers
- [x] Known limitations documented
- [x] All rented resources shut down
