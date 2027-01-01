# Nigehban Pakistan

Traffic analytics on a local video: detect vehicles, track stable IDs, count line crossings, project tracks onto road meters, estimate per-vehicle speed, flag wrong-way travel on one-way roads, and emit deduplicated JSONL events with evidence frames.

Repository: https://github.com/izoo2003/Nigehban-Pakistan

This README records the methods and the measured numbers. Phase 4 is done: the event bus, publisher, SQLite consumer, read-only API, live dashboard, multi-feed load test, one-command demo, 1-hour soak, and the architecture diagram. Phase 5 is done: CPU profile, TensorRT on a free Colab T4, Kafka and TimescaleDB checks, a GPU load test, and this write-up. The local demo stays on OpenVINO CPU.

## Reproduce the small demo

A stranger can start the one-camera demo with these steps on Windows.

1. Install Python 3.12 and a Redis-compatible server. This project uses Memurai Developer. See **Setup** and **Redis server (Memurai)** below.
2. From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Place the clip at `data/traffic stable.mp4`. Place the live weights at `models/yolo26n_local_openvino_model/`. Both paths are gitignored.
4. Start Memurai if it is not already running, then:

```powershell
python scripts/start_demo.py
```

5. Open `http://127.0.0.1:8000/`. The dashboard should show Live and camera `cctv_main`. Press Ctrl+C to stop the processes that command started.

2027-01-01 check: `GET /` returned 200 with the Traffic dashboard HTML. `GET /cameras` returned `cctv_main`. Live events were stored while the clip ran. After stop, port 8000 was closed.

The live demo uses `events.max_seconds: 60`. It does not need a GPU, Kafka, or TimescaleDB.

## Status

Phase 1 (steps 1.1 to 1.6), Phase 2 (steps 2.1 to 2.5), and Phase 3 (steps 3.1 to 3.5) are implemented and verified:

Phase 1:
1. Project setup
2. Frame-by-frame video reading
3. YOLO26n detection
4. OpenVINO export and a PyTorch comparison
5. ByteTrack tracking
6. Counting line

Phase 2:
1. 4-point road homography calibration (`scripts/calibrate_road.py`)
2. Bottom-center projection to road meters and bird's-eye debug plot (`scripts/project_debug.py`)
3. Source-timestamp per-track speed estimation (`scripts/evaluate_speed.py`)
4. Lane-polygon wrong-way detection with N-consistent-frame filtering (`scripts/evaluate_wrong_way.py`)
5. Deduplicated typed JSONL events with JPEG evidence frames (`scripts/analyze_video.py`)

Phase 3:
1. Hand-labelled 90-frame local test set and pretrained baseline
2. Local train/val/test split by source, with CVAT/YOLO labels
3. YOLO26n fine-tune on Colab from `models/yolo26n.pt`
4. Held-out mAP, day vs night, and error analysis
5. OpenVINO export and config switch to the 8-class local model

Phase 2 exit items:

| Exit item | Status |
| --- | --- |
| Median speed error measured and written in the README | Done. 2026-12-22 real-clock eval on the 4.1 m × 6.3 m quad: **1.01 km/h** median absolute error (**8.6%** median relative) on **5/5** hand-timed vehicles (`configs/eval_speed.yaml`). |
| Wrong-way precision and recall measured on labelled clips | Done for this camera. `data/traffic stable.mp4` is a **two-way** road, so `wrong_way.road_type: two_way` turns alerts off and `configs/eval_wrong_way.yaml` has no incidents. One-way detection stays in the code for later clips. Synthetic wrong-way unit tests still run. |
| All geometry tests pass without a model | Done. 213 pytest tests pass (including homography, top-down, speed, wrong-way, and event tests with zero model/video). |

The author re-ran every Phase 1 script on 2026-12-19 and confirmed the outputs, including `outputs/counting/counted.mp4`. Phase 2 measurements below were updated on 2026-12-22 after the larger calibration and the two-way road setting. Outputs include `outputs/phase2/analyzed.mp4`, `outputs/phase2/events.jsonl`, and `outputs/phase2/topdown_tracks.png`.

Phase 1 exit items:

| Exit item | Status |
| --- | --- |
| One command processes a video end to end | Done. `python scripts/count_video.py` reads, detects, tracks, counts, and writes the annotated video. |
| Count within 10% of a manual count | Done. With `counting.recount_cooldown_seconds: 1.0`, the 2026-12-19 run recorded 29 crossings (leftward 12, rightward 17) vs 29 manual (leftward 12, rightward 17), 0% total error. |
| FPS recorded in the README | Recorded below from the measured runs. |

Before the cooldown was added, both the 2026-12-17 and earlier 2026-12-19 runs recorded 32 crossings (about 10% high) because three tracks rebounded across the line within 0.4 s. No new manual tally was made on 2026-12-19.

## What the pipeline does

A box on one frame is not a count. The same vehicle appears in many frames. Tracking gives that vehicle one ID. The counting line turns “this ID was seen” into “this ID crossed this point.”

```
video file
  -> read one frame at a time (stride and resize from YAML)
  -> YOLO26n local OpenVINO, classes car / motorcycle / bus / truck / rickshaw / qingqi / van / ambulance
  -> ByteTrack, stable IDs
  -> bottom-center anchor -> road meters (homography)
  -> per-track speed (source-timestamp window) + lane wrong-way check
  -> bottom-center crosses counting line -> line_crossing events
  -> deduplicated JSONL events + evidence JPEGs
  -> each event published to the event bus (Redis Streams)
     -> separate consumer process -> SQLite
     -> FastAPI (`scripts/serve_api.py`) for cameras, events, counts, and the dashboard
     -> dashboard live events over WebSocket from a separate Redis consumer group
  -> annotated MP4, top-down trajectory plot, per-class per-direction totals
```

## Architecture

The demo is four local processes. The CV pipeline never talks to SQLite or FastAPI. Events move through Redis Streams. Two consumer groups read the same stream: `storage` writes SQLite, and `dashboard` fans live events out over WebSocket. REST reads come from SQLite only.

```mermaid
flowchart LR
  startDemo[start_demo.py] --> memurai[Memurai Redis]
  startDemo --> storeProc[store_events.py]
  startDemo --> apiProc[serve_api.py]
  startDemo --> pipeline[analyze_video.py]

  video[Video file] --> pipeline
  pipeline --> jsonl[JSONL and evidence]
  pipeline --> memurai

  memurai --> storeProc
  storeProc --> sqlite[(SQLite events.db)]
  sqlite --> apiProc
  memurai --> apiProc
  apiProc --> dashboard[Dashboard]
```

`scripts/run_feeds.py` is the multi-feed load test: looped readers, bounded queues, and one shared detector. `scripts/soak_demo.py` runs the same four demo processes for one hour and records RSS. `scripts/profile_pipeline.py` times each pipeline stage on this PC.

## Phase 5.1 profile

The 2026-12-31 profile ran 60 s of `data/traffic stable.mp4` at stride 2 with the local OpenVINO model. 900 frames took 181.8 s (5.0 FPS). The first 10 frames were warmup. Mean stage time on the remaining 890 frames:

| Stage | Mean ms | p50 ms | p95 ms | Share |
| --- | ---: | ---: | ---: | ---: |
| decode | 30.55 | 14.14 | 116.35 | 15.4% |
| inference | 148.84 | 87.34 | 439.72 | 75.1% |
| tracking | 2.00 | 0.98 | 3.91 | 1.0% |
| events | 0.27 | 0.07 | 0.68 | 0.1% |
| storage | 2.49 | 0.67 | 6.44 | 1.3% |
| draw | 7.50 | 5.33 | 16.12 | 3.8% |
| video_write | 6.57 | 4.90 | 13.27 | 3.3% |

**Bottleneck: inference.** It is three quarters of the timed stage time. Tracking, events, and SQLite storage are each a few milliseconds. The profile published and stored 51 events on stream `traffic:profile` and `outputs/phase5/profile_events.db`. Report: `outputs/phase5/profile_report.md`.

## Phase 5.2 TensorRT

The 2026-12-31 run used a free Colab Tesla T4 and a spending cap of $0. The Phase 3 weights were exported to an FP16 TensorRT engine. The local demo still uses OpenVINO on this PC.

Throughput on 200 timed frames after 10 warmup frames:

| Model | Batch | Mean ms | p50 ms | p95 ms | Images/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `yolo26n_local.pt` | 1 | 12.01 | 11.77 | 13.13 | 83.2 |
| TensorRT FP16 | 1 | 5.51 | 5.42 | 6.19 | 181.2 |
| TensorRT FP16 | 2 | 7.47 | 7.30 | 8.38 | 267.5 |
| TensorRT FP16 | 4 | 94.79 | 16.12 | 21.72 | 42.2 |
| TensorRT FP16 | 8 | 27.17 | 26.25 | 32.07 | 294.4 |

Batch 4 mean is far above its median because a few batches were much slower. Batch 8 had the highest measured throughput.

Accuracy on the frozen 90-frame test set: TensorRT mAP@0.50 present **0.3424**, Phase 3 **0.3423**. Reports: `outputs/phase5/phase5_tensorrt/`.

## Phase 5.3 Kafka and TimescaleDB

Kafka and TimescaleDB sit behind the same `EventBus` and `EventStore` interfaces as Redis and SQLite. The local demo still uses Redis and SQLite. This PC does not host Kafka or TimescaleDB.

The 5.3 check is: the shared bus and store tests pass on Kafka and TimescaleDB. The 2026-12-31 free Colab CPU re-run reported **75 passed, 22 skipped** in 48.01 s. The 22 skips are Redis tests. Report: `outputs/phase5/backends_report.md`. See `docs/colab_backends.md`.

## Phase 5.4 GPU load test

The 5.4 check is: p95 latency, dropped frames, and GPU use for 10, 25, 50 and 100 simulated feeds. The 2027-01-01 free Colab Tesla T4 run used one shared decode per worker and padded TensorRT batches to 8. Spending cap: $0. The local demo still uses OpenVINO on this PC. See `docs/colab_load_test.md`. Report: `outputs/phase5/load_test_report.md`.

| Feeds | Workers | FPS | p95 lag s | Drops | Drop ratio | GPU mean % | GPU p95 % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 125.87 | 0.149 | 721 | 0.160 | 22.6 | 32.6 |
| 25 | 1 | 181.69 | 0.182 | 5775 | 0.514 | 24.5 | 31.0 |
| 25 | 2 | 128.04 | 0.313 | 7209 | 0.652 | 17.0 | 34.9 |
| 50 | 2 | 124.95 | 0.311 | 15398 | 0.804 | 17.2 | 30.3 |
| 100 | 2 | 126.45 | 0.395 | 25441 | 0.870 | 15.8 | 29.0 |

10 feeds stayed under the 0.5 drop-ratio limit. Later levels dropped more frames while GPU mean stayed 15.8–24.5%, so this T4 was not the bottleneck. Triton and DeepStream were not added.

## Phase 5 benchmark table

| Step | Hardware | Settings | Measured result |
| --- | --- | --- | --- |
| 5.1 profile | Windows i5-6500T, OpenVINO CPU | 60 s clip, stride 2, 10 warmup frames | 900 frames in 181.8 s (5.0 FPS). Inference 148.84 ms mean, 75.1% of timed stage time. |
| 5.2 TensorRT | Free Colab Tesla T4 | FP16 engine, batch 8, 200 timed frames | 27.17 ms mean, 294.4 images/s. Test mAP@0.50 present 0.3424 vs Phase 3 0.3423. |
| 5.3 backends | Free Colab CPU | Shared bus, store, and consumer tests | 75 passed, 22 skipped. Kafka and TimescaleDB ran. |
| 5.4 load test | Free Colab Tesla T4 | 10/25/50/100 feeds, 30 s, batch 8 | 10 feeds / 1 worker: 125.87 FPS, p95 lag 0.149 s, drop ratio 0.160, GPU mean 22.6%. |

## Cost per 100 feeds

Phase 5 used free Colab only. The measured bill is **$0**.

The 5.4 T4 kept 10 feeds under the 0.5 drop-ratio limit. 100 / 10 = 10, so 100 feeds of this kind would need **10** such T4s. That count is arithmetic from the measured table. It is not a rental quote.

## Benchmark charts

`python scripts/write_phase5_charts.py` reads the measured reports and writes SVG charts under `outputs/phase5/charts/`:

- `profile_stage_ms.svg`
- `tensorrt_images_per_s.svg`
- `load_test_fps.svg`
- `load_test_p95_lag.svg`
- `load_test_drop_ratio.svg`
- `load_test_gpu_mean.svg`

## 2-minute demo video

`python scripts/make_demo_video.py` runs the analysis path for 120 s, then blurs faces and plates. YuNet detects faces. A dedicated YOLO plate detector finds plates. Plate boxes that cover more than 3% of the frame are dropped, because a false full-frame hit would blur the whole clip. The 2027-01-01 run wrote 1800 frames, 390 face boxes, and 460 plate boxes. The published clip is `outputs/phase5/demo_2min.mp4`. Counts are in `outputs/phase5/demo_blur_report.md`. The live 60 s demo is unchanged.

The planned Hugging Face YOLO26n plate weights returned HTTP 401 from this environment, so the clip uses `models/license_plate_detector.pt` (class `license_plate`) with the same Ultralytics stack. Face weights are `models/face_detection_yunet_2026may.onnx`.

Phase 1 only (count, no speed or JSONL): `python scripts/count_video.py`. Full Phase 2: `python scripts/analyze_video.py`.

Current counting line, as fractions of the frame:

- start `[0.55, 0.38]` — far side of the road
- end `[0.45, 0.88]` — near side of the road
- placed across the open asphalt between the pole and the tree
- on the 960x540 processed frame this is pixel line `(528, 205) -> (432, 475)`

Directions:

- `leftward`: the anchor moves onto the positive side of the directed line (right side to left side)
- `rightward`: the anchor moves onto the negative side (left side to right side)

## Hardware

Local demo and CPU numbers in this README were measured on:

- Windows
- Intel Core i5-6500T, 2.50 GHz, 4 cores
- 8 GB RAM
- Intel HD Graphics 530
- No NVIDIA GPU and no CUDA

Inference on this PC is on the CPU. PyTorch is the CPU build. OpenVINO also runs on the CPU. The machine does not train models. Phase 3 training, TensorRT, Kafka/Timescale checks, and the 5.4 load test ran on free Colab. Those Colab runtimes were disconnected after the reports were copied back.

Video is read one frame at a time. The whole clip is not loaded into memory. The benchmark script is the exception that keeps a fixed set of already-read frames in RAM so both backends see the same images: 210 frames of `(540, 960, 3)`, 327 MB, on the 2026-12-19 run.

## Software

Measured environment:

- Python 3.12.10
- numpy 2.5.5
- opencv-python 5.1.0.95
- openvino 2026.5.1
- pyyaml 6.0.5
- redis 8.2.1 (Python client)
- Memurai Developer 4.1.2 (local Redis-compatible server, reports Redis 7.2.5)
- supervision 0.34.0
- torch 2.14.1 (CPU)
- torchvision 0.29.1
- trackers 2.7.1
- ultralytics 8.4.244
- pytest 9.2.0
- ruff 0.17.7

ByteTrack is used from the `trackers` package. This supervision version no longer provides `sv.ByteTrack`.

Pinned installs are in `requirements.txt`.

## Sample clip

Measurements use `data/traffic stable.mp4`:

- fixed CCTV view
- 1280x720
- 30.00 FPS
- 30593 frames reported
- about 17 minutes

The video is not in git. Place it at `data/traffic stable.mp4`, or change `video.path` in `configs/pipeline.yaml`.

An earlier clip, a multi-location handheld compilation, was used only for the first detection check and then replaced. It is not the clip behind the tracking and counting numbers.

## Setup

From the repository root, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use the CPU build of PyTorch. This PC has no CUDA GPU.

Weights and outputs are gitignored:

- `models/yolo26n.pt` — pretrained detector weights used as the Phase 3 baseline. If the file is missing, Ultralytics can download it on the first detection run.
- `models/yolo26n_openvino_model/` — Phase 1 OpenVINO export of the pretrained model
- `models/yolo26n_local.pt` — fine-tuned 8-class weights copied from `outputs/phase3/yolo26n_local/weights/best.pt`
- `models/yolo26n_local_openvino_model/` — live OpenVINO export of the fine-tuned model
- `models/face_detection_yunet_2026may.onnx` — YuNet face detector used only for the published demo clip
- `models/license_plate_detector.pt` — YOLO plate detector used only for the published demo clip
- `data/` — the video
- `outputs/` — sample frames and annotated videos

Check the environment:

```powershell
python scripts/check_setup.py
python -m pytest -q
python -m ruff check src tests scripts
```

Last full test run recorded in development, 2026-12-29: 333 tests passed, 0 skipped, ruff clean. Geometry, counting, homography, speed, wrong-way, and event tests run without a model and without a video.

Every script accepts `--config`, default `configs/pipeline.yaml`.

### Redis server (Memurai)

The Redis event bus needs a Redis server. On Windows this project uses Memurai Developer, which is free for development and testing. `scripts/analyze_video.py` needs it unless `event_bus.backend` is `memory`. `scripts/store_events.py` and `scripts/watch_events.py` always need it. The other scripts do not.

```powershell
winget install -e --id Memurai.MemuraiDeveloper
```

On this PC the winget install failed with error 1603, because one installer step ran without admin rights. Running the same MSI from an **elevated** PowerShell worked. `ADD_FIREWALL_RULE=0` keeps the server reachable from this PC only:

```powershell
msiexec /i Memurai-Developer-v4.1.2.msi /passive ADD_FIREWALL_RULE=0
```

Check it, then cap its memory. `noeviction` makes Redis return an error when it is full, so events are never removed silently:

```powershell
& "C:\Program Files\Memurai\memurai-cli.exe" ping      # PONG
& "C:\Program Files\Memurai\memurai-cli.exe" config set maxmemory 256mb
& "C:\Program Files\Memurai\memurai-cli.exe" config set maxmemory-policy noeviction
& "C:\Program Files\Memurai\memurai-cli.exe" config rewrite
```

Turn on the append-only file, which writes new events to disk about once per second. Without it, Memurai saves only periodic snapshots:

```powershell
& "C:\Program Files\Memurai\memurai-cli.exe" config set appendonly yes
Start-Sleep -Seconds 5
& "C:\Program Files\Memurai\memurai-cli.exe" config rewrite
```

The last command must print `OK`, or the setting is lost at the next restart. On this PC it failed with `Invalid argument` when it ran straight after the first one, and worked when repeated about a minute later.

The Developer edition has a 10-day uptime limit. To restart it, from an elevated PowerShell:

```powershell
Restart-Service Memurai
```

To use another server, set the `REDIS_URL` environment variable. It overrides `event_bus.redis_url`, which keeps passwords out of the YAML.

## How to run Phase 1

Run these from the repository root with the venv activated.

### 1. Read the video

```powershell
python scripts/read_video.py
```

Logs source resolution, FPS, reported frame count, stride, resize, frames kept, and elapsed time.

2026-12-19 result:

- source 1280x720 at 30.00 FPS, 30593 frames reported
- stride 2, resize width 960, max frames unset
- frames kept 15295, last source frame index 30588
- output size 960x540, last timestamp 1019.60 s
- elapsed 103.70 s, 147.5 kept frames per second

Stride 2 means keep one frame, skip one. The processed rate is 15 FPS. Timestamps stay on the source clock, so skipping frames does not change the time attached to a kept frame.

### 2. Detect sample frames

```powershell
python scripts/detect_samples.py
```

Saves 10 annotated frames under `outputs/detections/`.

Historical Phase 1 settings: pretrained YOLO26n, `imgsz` 640, confidence 0.25, classes `car`, `motorcycle`, `bus`, `truck`, device `cpu`. After Phase 3.5 the live pipeline uses the fine-tuned 8-class OpenVINO model. Frames are resized to width 960 before inference. The model letterboxes its input to the configured image size.

2026-12-19 result:

| Frame | Time (s) | Detections | Inference |
| --- | --- | --- | --- |
| 0 | 0.00 | 3: motorcycle 1, bus 1, truck 1 | 433 ms |
| 3059 | 101.97 | 3: truck 2, bus 1 | 58 ms |
| 6118 | 203.93 | 2: motorcycle 1, truck 1 | 55 ms |
| 9177 | 305.90 | 2: truck 1, bus 1 | 55 ms |
| 12236 | 407.87 | 3: motorcycle 1, truck 1, bus 1 | 53 ms |
| 15295 | 509.83 | 2: car 1, bus 1 | 57 ms |
| 18354 | 611.80 | 1: bus 1 | 54 ms |
| 21413 | 713.77 | 3: motorcycle 3 | 53 ms |
| 24472 | 815.73 | 1: motorcycle 1 | 53 ms |
| 27531 | 917.70 | 4: car 1, motorcycle 1, bus 1, truck 1 | 55 ms |

Totals across those 10 frames: motorcycle 8, bus 7, truck 7, car 2.

The first call is slow because the model loads and the first graph runs. Later frames were 53–58 ms. The 2026-12-17 check on the same clip measured 57–81 ms after a 530 ms first call.

### 3. Export OpenVINO

```powershell
python scripts/export_openvino.py
```

Exports the weights named in `configs/pipeline.yaml` to OpenVINO FP32 at `imgsz` 640, static input `640x640`. The 2026-12-19 numbers below are the pretrained export. Phase 3.5 exported `models/yolo26n_local.pt` to `models/yolo26n_local_openvino_model/`.

2026-12-19 result:

- YOLO26n: 120 layers, 2,408,932 parameters, 5.5 GFLOPs
- PyTorch weight file about 5.3 MB
- OpenVINO export finished in 4.0 s
- folder `models/yolo26n_openvino_model/` reported as 9.6 MB by the exporter and 10.1 MB by the script
- files: `metadata.yaml`, `yolo26n.bin`, `yolo26n.xml`
- script time 4.6 s
- model input `(1, 3, 640, 640)`, output `(1, 84, 8400)`

### 4. Compare PyTorch and OpenVINO

```powershell
python scripts/benchmark_backends.py
```

Method:

- read the same frames once, stride and resize from the video config
- 10 untimed warmup calls, then 200 timed frames
- both models use the same detection classes, confidence, and `imgsz`
- a `*_openvino_model` folder runs on OpenVINO; a `.pt` file runs on PyTorch
- the first model in `benchmark.models` is the reference
- two boxes of the same class match when IoU is at least 0.5

2026-12-19 result:

| Backend | Model input | Mean latency | Median | p95 | Min | Max | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch `models/yolo26n.pt` | `(1, 3, 384, 640)` | 53.3 ms | 53.1 ms | 54.7 ms | 51.8 ms | 62.5 ms | 18.8 |
| OpenVINO `models/yolo26n_openvino_model` | `(1, 3, 640, 640)` | 47.0 ms | 42.8 ms | 69.9 ms | 41.5 ms | 234.9 ms | 21.3 |

Stage times, mean ms:

| Backend | Preprocess | Inference | Postprocess |
| --- | --- | --- | --- |
| PyTorch | 1.9 | 49.7 | 1.1 |
| OpenVINO | 3.5 | 41.3 | 1.4 |

Other timings from that run:

- PyTorch load 374 ms, first call 230 ms
- OpenVINO load 5 ms, first call 3437 ms (graph compile)
- detections on the 200 timed frames: PyTorch 350 (motorcycle 72, truck 158, car 26, bus 94); OpenVINO 361 (motorcycle 73, truck 156, car 26, bus 106)
- agreement at IoU >= 0.50: 344 matched; 98.3% of PyTorch boxes found in the OpenVINO output; 95.3% of OpenVINO boxes confirmed by PyTorch; mean matched IoU 0.993
- OpenVINO speed-up over PyTorch: 1.13x

The input shapes differ. PyTorch letterboxes a 960x540 frame to 384x640. The exported OpenVINO model is fixed at 640x640. The FPS comparison is still on the same source frames, but the tensors are not the same size.

Earlier development benchmarks on 2026-12-17, same method:

- run 1: PyTorch 61.1 ms mean / 16.4 FPS, OpenVINO 50.9 ms / 19.7 FPS, 1.20x
- run 2: PyTorch 62.4 ms / 16.0 FPS, OpenVINO 55.8 ms / 17.9 FPS, 1.12x
- OpenVINO first call 2.0–3.0 s, PyTorch about 0.3 s
- same agreement figures: 98.3% found, 95.3% confirmed, mean matched IoU 0.993

FPS moves from run to run on this CPU. The table above is the latest full re-run.

### 5. Track

```powershell
python scripts/track_video.py
```

Runs detection and ByteTrack for the first 120 seconds and writes `outputs/tracking/tracked_stride2.mp4`. `track_video.py` also accepts `--stride` to override `video.stride`.

Tracking settings used for the recorded run:

- processed rate 15 FPS (source 30 FPS, stride 2)
- high confidence 0.4
- activation confidence 0.4
- match IoU 0.1
- confirm a new ID after 2 consecutive processed frames
- keep a lost track for 2.0 s
- report tracks shorter than 1.0 s as likely fragments

Activation must be at least the high-confidence threshold. In this tracker, only first-pass boxes can start a track, so a lower activation value would do nothing.

2026-12-19 result:

- 1800 frames, video time through 119.9 s
- processed 1800 frames in 129.9 s
- 13.9 FPS including decode, draw, and write
- detections 3455, with a confirmed track ID 2968 (86%)
- 117 unique IDs
- median lifetime 0.7 s
- 64 tracks shorter than 1.0 s (55%)

Longest tracks on that run:

| ID | Majority label | Start | End | Duration | Frames | Class votes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | truck | 0.1 s | 28.1 s | 28.0 s | 254 | bus 87, truck 164, car 3 |
| 79 | truck | 77.5 s | 102.7 s | 25.1 s | 227 | bus 34, truck 175, car 5, motorcycle 13 |
| 72 | truck | 72.7 s | 86.2 s | 13.5 s | 176 | motorcycle 2, truck 154, bus 3, car 17 |
| 21 | truck | 27.5 s | 38.8 s | 11.3 s | 114 | truck 98, motorcycle 16 |
| 39 | truck | 42.5 s | 51.9 s | 9.3 s | 107 | truck 92, motorcycle 2, bus 13 |

Track `#1` is the parked van. It stayed on one ID for 28 seconds even though the detector switched the label among bus, truck, and car.

2026-12-17 tracking notes, same clip and settings:

- end-to-end tracking was 11.7 FPS
- 86% of 3455 detections carried an ID, 117 IDs, 55% shorter than 1 s
- stride 1, 2, and 3 made little difference to broken IDs, so stride 2 was kept
- short tracks came from confidence flicker and occlusion by the pole and the tree, not from frame skip
- visual check: a motorcycle kept its ID while crossing the near lane, including behind the tree

### 6. Count

```powershell
python scripts/count_video.py
```

This is the end-to-end command. It processes the first 60 seconds, draws tracks, the counting line, and the running totals, and writes `outputs/counting/counted.mp4`.

Counting method:

1. The anchor is the bottom-center of the box, where the vehicle meets the road.
2. The counter remembers the previous anchor of each track ID.
3. A crossing is recorded only when the segment from the previous anchor to the current anchor intersects the finite counting-line segment. Crossing the infinite line beside the segment does not count.
4. Direction comes from which side of the directed line the anchor moves to. The two sides are named in the config.
5. The class written on the crossing is the label that ID has had most often, including the crossing frame. One bad frame does not rename the vehicle.
6. Each ID is counted once per direction, with a per-track cooldown (`recount_cooldown_seconds: 1.0` of real time) so sub-second box jitter back across the line does not add a reverse count. A genuine return after the cooldown counts the other direction once.
7. A track seen for the first time is not counted until it has a previous position.

2026-12-19 result (with `recount_cooldown_seconds: 1.0`):

- 900 frames, first 60 seconds, stride 2
- processed 900 frames in 136.0 s (6.6 FPS including decode, draw, and write under concurrent system load; earlier unloaded 2026-12-19 run on the same 900 frames was 74.9 s / 12.0 FPS, and 2026-12-17 was 76.1 s / 11.8 FPS)
- leftward: bus 1, motorcycle 6, truck 5
- rightward: car 2, motorcycle 13, truck 2
- crossings: 29

Crossing log from the 2026-12-19 cooldown run:

| Time (s) | Track | Class | Direction |
| --- | --- | --- | --- |
| 3.60 | 3 | motorcycle | rightward |
| 4.67 | 5 | motorcycle | leftward |
| 9.67 | 8 | truck | rightward |
| 10.20 | 7 | motorcycle | rightward |
| 11.80 | 4 | truck | leftward |
| 12.80 | 10 | motorcycle | rightward |
| 14.47 | 9 | truck | leftward |
| 16.93 | 11 | car | rightward |
| 17.67 | 13 | motorcycle | rightward |
| 21.07 | 17 | motorcycle | rightward |
| 23.13 | 19 | motorcycle | leftward |
| 27.13 | 20 | bus | leftward |
| 27.60 | 1 | truck | leftward |
| 31.00 | 24 | truck | rightward |
| 34.40 | 29 | car | rightward |
| 36.33 | 34 | motorcycle | rightward |
| 37.87 | 21 | truck | leftward |
| 41.80 | 37 | motorcycle | leftward |
| 43.20 | 38 | motorcycle | rightward |
| 46.53 | 45 | motorcycle | rightward |
| 46.93 | 47 | motorcycle | leftward |
| 49.27 | 49 | motorcycle | rightward |
| 51.93 | 52 | motorcycle | rightward |
| 53.73 | 51 | motorcycle | rightward |
| 55.07 | 53 | motorcycle | rightward |
| 56.67 | 55 | motorcycle | rightward |
| 57.73 | 50 | truck | leftward |
| 58.27 | 57 | motorcycle | leftward |
| 58.53 | 58 | motorcycle | leftward |

## Manual count comparison

On 2026-12-17 the same 60-second clip and the same line were counted by hand. A passage counted only when the vehicle crossed that line.

| | Leftward | Rightward | Total |
| --- | --- | --- | --- |
| System, 2026-12-19 (1.0 s cooldown) | bus 1, motorcycle 6, truck 5 (12) | car 2, motorcycle 13, truck 2 (17) | 29 |
| System, pre-cooldown (2026-12-17 / 2026-12-19) | bus 1, motorcycle 9, truck 5 (15) | car 2, motorcycle 13, truck 2 (17) | 32 |
| Manual, 2026-12-17 | car 2, motorcycle 7, truck 1, rickshaw 2 (12) | car 2, motorcycle 13, truck 1, rickshaw 1 (17) | 29 |

With the 1.0 s cooldown, the system total matches the manual total (29 vs 29, 0% error, within the 10% Phase 1 exit bar) and both direction totals match (leftward 12 vs 12, rightward 17 vs 17).

What changed and what still differs:

- The three sub-second rebounds from the pre-cooldown run (`#17` at 21.07 s / 21.20 s, `#34` at 36.33 s / 36.67 s, and `#38` at 43.20 s / 43.60 s) are now suppressed.
- The red and white van is still counted twice leftward after an ID switch (`#20` as bus at 27.13 s, then `#1` as truck at 27.60 s), offset by one missed leftward motorcycle (6 vs 7).
- Class names still disagree with the scene because the pretrained model has no rickshaw or Qingqi class (rickshaws are labelled truck or motorcycle, and cars/vans sometimes switch among car, bus, and truck). Fine-tuning in Phase 3 addresses class accuracy.

## Measured FPS summary

Phase 1 figures are from the 2026-12-19 re-run. Phase 2 analysis FPS is from the 2026-12-22 two-way runs. All of these are on the i5-6500T CPU.

| Stage | What was timed | Result |
| --- | --- | --- |
| Video read | stride 2, resize to 960x540, whole clip | 147.5 kept frames/s, 103.70 s |
| Detection, after warmup | one 960x540 frame, PyTorch | about 53–58 ms |
| Detection benchmark | 200 frames, PyTorch | 53.3 ms mean, 18.8 FPS |
| Detection benchmark | 200 frames, OpenVINO | 47.0 ms mean, 21.3 FPS |
| Tracking video | 120 s, detect + track + draw + write | 13.9 FPS |
| Counting video | 60 s, detect + track + count + draw + write | 12.0 FPS |
| Phase 2 analysis | 60 s, detect + track + count + speed + JSONL + draw + write (two-way, 2026-12-22) | 12.1 FPS |
| Phase 2 analysis | 300 s, same pipeline (two-way, 2026-12-22) | 12.0 FPS |

These FPS values are not the camera’s 30 FPS. They are how fast this PC processed the configured pipeline.

## How to run Phase 2

Run these from the repository root with the venv activated.

### 1. Road calibration (Step 2.1)

Verify the pre-seeded 4-point road homography and save the metric grid overlay:

```powershell
python scripts/calibrate_road.py --verify-only
```

To interactively click 4 new road corners and write normalized coordinates back to `configs/pipeline.yaml`:

```powershell
python scripts/calibrate_road.py --save
```

2026-12-22 calibration result on `data/traffic stable.mp4` (4.1 m × 6.3 m road quad). The larger trapezoid puts far-lane box bottoms inside the speed region.

- Reference check (motorcycle front-to-rear tire contact): measured **1.27 m** vs **1.30 m** expected (**2.07% error**, within 10%).
- Overlay written to `outputs/calibration/calibration_check.jpg`.

### 2. Metric projection and top-down plot (Step 2.2)

```powershell
python scripts/project_debug.py --seconds 25
```

Projects each track's bottom-center anchor to road meters and saves `outputs/projection/topdown_tracks.png`. Visually confirmed Pakistani left-hand lane directions on this camera: **far lane flows rightward (`[+1, 0]`)**, **near lane flows leftward (`[-1, 0]`)**.

### 3. Speed evaluation (Step 2.3)

```powershell
python scripts/evaluate_speed.py
```

`SpeedEstimator` computes road-plane displacement over a rolling `0.4 s` real-time window. This clip is sped up, so `video.time_scale: 1.30` converts video time to real time (`real_dt = video_dt × 1.30`). A reading is emitted only after that window is full, and only when the box bottom-center is inside the calibrated road quad. Sub-`0.35 m` jitter is clamped to `0.0 km/h`, spikes above `140 km/h` are dropped, and EMA (`alpha = 0.50`) smooths the result.

2026-12-22 comparison against vehicles hand-timed on the road grid (`configs/eval_speed.yaml`), using real elapsed time and the 4.1 m × 6.3 m quad:

| Vehicle | Track | Hand-timed GT | Estimated | Abs error | Rel error |
| --- | --- | --- | --- | --- | --- |
| Motorcycle rightward (blue shirt) | #13 | 25.1 km/h (4.83 m / 0.69 s real) | 24.1 km/h | 1.0 km/h | 4.0% |
| Motorcycle near lane (black shirt) | #16 | 7.4 km/h (3.72 m / 1.82 s real) | 6.7 km/h | 0.6 km/h | 8.6% |
| Painted truck rightward | #24 | 15.8 km/h (6.10 m / 1.39 s real) | 14.4 km/h | 1.5 km/h | 9.3% |
| Honda Vezel car rightward | #29 | 13.6 km/h (5.25 m / 1.39 s real) | 12.7 km/h | 0.9 km/h | 6.9% |
| Motorcycle leftward (red) | #47 | 20.4 km/h (5.40 m / 0.95 s real) | 17.8 km/h | 2.6 km/h | 12.7% |

- **Median absolute speed error:** **1.01 km/h** (5/5 vehicles scored)
- **Median relative speed error:** **8.6%**
- All five estimates sit slightly below the hand-timed speeds. `#47` has the largest error.
- Earlier real-clock figures (1.92 km/h / 10.5% on 3 vehicles) used a smaller quad that left `#24` and `#29` unscored. The 2026-12-19 figures (4.88 km/h / 18.4%) used video-clock timestamps.

### 4. Wrong-way evaluation (Step 2.4)

```powershell
python scripts/evaluate_wrong_way.py
```

`WrongWayDetector` checks lane containment via ray-casting `point_in_polygon`, ignores sub-`0.15 m` steps so stationary vehicles never accumulate alerts, and flags a track only after `5` consecutive opposing steps (`cos <= -0.5`) covering at least `1.5 m`. That detector is for **one-way** roads.

This camera is a two-way road: both directions, and travel toward or away from the camera, are legal. Set `wrong_way.road_type: two_way` in `configs/pipeline.yaml`. With that setting, `evaluate_wrong_way.py` logs that detection is off and returns, and `analyze_video.py` writes no `wrong_way` events. Later one-way clips can set `road_type: one_way` and fill `configs/eval_wrong_way.yaml` with labelled incidents.

2026-12-22 result on this two-way clip:

- `evaluate_wrong_way.py`: two-way detection off
- 60 s analysis: **0** `wrong_way` events
- 300 s analysis: **0** `wrong_way` events

### 5. End-to-end Phase 2 analysis and JSONL events (Step 2.5)

```powershell
python scripts/analyze_video.py --seconds 60
```

Streams the clip once and writes:

- `outputs/phase2/analyzed.mp4` — annotated video with lane polygons, speed labels (`km/h`), counting line totals, and red `WRONG WAY` alerts on one-way clips
- `outputs/phase2/events.jsonl` — typed deduplicated events (`line_crossing`, `wrong_way`, `overspeed`), one event per incident
- `outputs/phase2/evidence/<run_id>/*.jpg` — annotated evidence frames for `wrong_way` and `overspeed` events
- `outputs/phase2/topdown_tracks.png` — bird's-eye metric trajectory summary

2026-12-22 result after the two-way setting (60 s, 900 frames, stride 2): 74.3 s (**12.1 FPS**), **29 unique events**, all `line_crossing`, **0** `wrong_way`.

2026-12-22 result (300 s, 4500 frames, stride 2): 375.5 s (**12.0 FPS**), **138 unique events**, all `line_crossing` (59 leftward, 79 rightward), **0** `wrong_way`, **0** `overspeed`, 0 duplicate event IDs.

## Phase 3 results

Held-out test set: 90 frames, 227 boxes, 50 day CCTV from `traffic stable.mp4` and 40 night dashcam. Same thresholds as the baseline: CPU, `imgsz` 640, eval confidence 0.001, operating confidence 0.25, IoU 0.50. Colab val mAP50 0.87883 is not the test score.

| Metric | Baseline YOLO26n | Fine-tuned `best.pt` |
| --- | ---: | ---: |
| mAP@0.50 present classes | 0.2641 | 0.3423 |
| mAP@0.50:0.95 present classes | 0.2015 | 0.2620 |
| Day mAP@0.50 | 0.3624 | 0.3202 |
| Night mAP@0.50 | 0.3262 | 0.3985 |

| Class | GT | Baseline AP@0.50 | Fine-tuned AP@0.50 |
| --- | ---: | ---: | ---: |
| car | 86 | 0.7854 | 0.7051 |
| motorcycle | 69 | 0.7154 | 0.7388 |
| bus | 0 | 0.0000 | 0.0000 |
| truck | 3 | 0.3477 | 0.0000 |
| rickshaw | 5 | 0.0000 | 0.8020 |
| qingqi | 2 | 0.0000 | 0.0337 |
| van | 61 | 0.0000 | 0.1163 |
| ambulance | 1 | 0.0000 | 0.0000 |

Phase 3 exit items:

| Exit item | Status |
| --- | --- |
| Fine-tuned model beats the baseline on the same held-out test set | Done. Present-class mAP@0.50 rose from 0.2641 to 0.3423. |
| Rickshaw and Qingqi are detected as their own classes | Done, with a Qingqi limit. Rickshaw AP@0.50 is 0.8020. Qingqi AP@0.50 is 0.0337: the class fires, and false Qingqi boxes are common. |
| Results table is in the README | Done. This section. |

2026-12-29 deploy measurements after switching `configs/pipeline.yaml` to `models/yolo26n_local_openvino_model`:

- OpenVINO export: 6.7 s, folder 10.0 MB, files `metadata.yaml`, `yolo26n_local.bin`, `yolo26n_local.xml`, 8 classes
- Benchmark run 1, 200 timed frames: PyTorch 70.5 ms / 14.2 FPS; OpenVINO 120.6 ms / 8.3 FPS; agreement 87.0% of PyTorch boxes found, mean matched IoU 0.980
- Benchmark run 2: PyTorch 114.8 ms / 8.7 FPS; OpenVINO 126.7 ms / 7.9 FPS; same 87.0% agreement
- Counting, 60 s, 900 frames: 134.3 s, **6.7 FPS**, **51** crossings (leftward bus 2, car 2, motorcycle 15; rightward bus 2, car 3, motorcycle 24, qingqi 3). The old manual tally on this clip was 29, so the deployed count is high.
- Analysis, 60 s, 900 frames: 79.4 s, **11.3 FPS**, 51 unique events, all `line_crossing`, 0 `wrong_way`
- Speed eval after rematching ByteTrack IDs: 5/5 vehicles, median abs error **1.35 km/h**, median rel **9.4%**
- Wrong-way eval: two-way road, detection off

Reports: `outputs/phase3/baseline_report.md`, `outputs/phase3/finetuned_report.md`, `outputs/phase3/error_analysis.md`.

## Start the demo

One command starts the single-camera demo:

```powershell
python scripts/start_demo.py
```

It checks Redis, starts Memurai if that local service is stopped, starts `store_events.py`, waits until `data/events.db` exists, starts `serve_api.py`, waits until `http://127.0.0.1:8000/` and `/cameras` respond, then starts `analyze_video.py`. Open the printed dashboard URL. Press Ctrl+C to stop the processes this command started. Memurai stays running.

`scripts/run_feeds.py` remains the multi-feed load test. Two feeds already saturate this PC, so the demo uses one camera.

2026-12-31 check: Redis was already reachable. `GET /` returned 200 and the Traffic dashboard HTML. `GET /cameras` returned `cctv_main`. The page showed Live, camera `cctv_main`, and live event rows. On the stop check, the first event of that run was stored, Ctrl+C stopped the child processes, and port 8000 closed.

The 1-hour run is a separate command:

```powershell
python scripts/soak_demo.py
```

It starts the same demo processes, loops the clip for `soak.duration_seconds`, samples process RSS, and writes `outputs/phase4/soak_report.md`. Finished tracks are dropped after `tracking.lost_track_seconds`. The 60 s demo command is unchanged.

2026-12-31 soak: 3600.2 s. SQLite events rose from 715 to 2013. Last logged progress was 31800 frames at video t=2120.1 s, 8.9 FPS, so the clip looped. `/`, `/cameras` and `/counts` returned 200 at the end. RSS early/late median MB: pipeline 466.7/245.7, store 37.5/18.2, API 68.7/66.0, Memurai 12.8/12.8. Peak pipeline RSS was 477.4 MB. Late RSS fell; it did not grow. After stop, no demo processes remained and port 8000 closed.

## Phase 4: event bus (Step 4.1)

`EventBus` in `src/traffic/events/bus.py` is an ordered log of events with two implementations: `InMemoryEventBus` for tests and single-process runs, and `RedisStreamsEventBus`. `create_event_bus` picks one from `event_bus.backend`.

- Each consumer group sees every event. Consumers inside one group share the events.
- An event stays pending until it is acknowledged, so a consumer that crashes can read it again. Delivery is at-least-once: an event can arrive twice.
- The stream keeps the newest `event_bus.max_length` events. An unread event older than that is lost.

```powershell
python -m pytest tests/test_event_bus.py -v -rs
```

2026-12-29 result for step 4.1: 36 passed, 0 skipped. That was 16 shared tests on each implementation, 2 Redis-only tests, and 2 factory tests. When Redis is not running, the tests that need it skip with a message.

## Phase 4: producer (Step 4.2)

`scripts/analyze_video.py` publishes each event as soon as it is detected. To see them arrive, start the watcher in one terminal and the pipeline in another:

```powershell
python scripts/watch_events.py
python scripts/analyze_video.py --seconds 60
```

Each event carries `camera_id`, `run_id`, and `emitted_at` (real UTC time; `timestamp_s` stays on the video clock). Track IDs restart in every run, so the event ID includes the camera and run, and processing the same clip again produces new events:

```
cctv_main:20261229T104719-489d:line_crossing:3:rightward
```

If Redis fails:

- **At startup:** the script stops with an error before the model loads.
- **Mid-run:** the video keeps processing. Every event is written to JSONL first. After a failed publish, the bus is skipped for `event_bus.publish_retry_seconds`, then tried again. Missed events are not resent, and the final log line reports how many there were. The next run overwrites the JSONL file, so copy it if you need them.

2026-12-29 measurements, 60 s of video, 51 events per run:

- Live: events reached the watcher 0 to 3 ms after they were created. The first arrived 93 s before the pipeline finished.
- Two runs gave 102 stream entries, equal to both JSONL files in order, with 0 shared IDs.
- Server killed after 20 events: the run finished, JSONL had all 51, and 31 were reported unpublished. The failed attempts took 12.0 s in total, about 2 s each.
- Publishing 51 events took 0.015 to 0.048 s per run.
- Speed varied from 8.8 to 13.6 FPS across five Redis runs and from 10.3 to 11.3 FPS across two memory-bus runs. The fastest run used Redis with the watcher open, so the variation comes from other load on the PC, not the bus.

## Phase 4: consumer and storage (Step 4.3)

`scripts/store_events.py` reads events from the bus and saves them to `data/events.db` until Ctrl+C. Run it next to the pipeline:

```powershell
python scripts/store_events.py
python scripts/analyze_video.py --seconds 60
```

The order does not matter. Events wait in the stream while the consumer is off. It can be killed and restarted at any time:

- **Nothing is lost.** An event is acknowledged only after SQLite has committed it. If the consumer dies before that, the event is still pending and is read again on restart.
- **Nothing is duplicated.** If the consumer dies between the commit and the acknowledgement, the event arrives twice. `event_id` is the primary key, so the second copy is ignored.

If something fails:

- **Redis is down:** the consumer waits `event_storage.retry_seconds`, then tries again until Redis is back.
- **SQLite cannot save:** the consumer stops with an error and leaves the events pending. Fix the cause and restart it.
- **A stream entry cannot be decoded:** the consumer stops with an error instead of skipping it.

Run one consumer per `event_storage.consumer` name, and keep that name fixed. Pending events belong to it.

2026-12-29 measurements:

- Automated test: 2000 events, with the real process killed 4 times while work remained. SQLite ended with exactly the 2000 published events and 0 pending. In one inspected run, 3 of the 4 restarts received 5 events they had already stored, and ignored them. The test passed on all 7 runs.
- Live: the consumer was killed after 15 events of a 60 s pipeline run and stayed off for 13 s, while 10 more events arrived. After the restart, SQLite held the same 51 events as `events.jsonl`, in the same order, with 0 pending.

## Phase 4: API (Step 4.4)

`scripts/serve_api.py` reads `data/events.db` and serves JSON on `http://127.0.0.1:8000`. Start the consumer first so the database exists:

```powershell
python scripts/store_events.py
python scripts/serve_api.py
```

The API is a separate process. It does not load YOLO and opens SQLite read-only. REST reads SQLite. Live dashboard events come from Redis.

| Endpoint | What it returns |
| --- | --- |
| `GET /cameras` | The configured `video.camera_id`, plus any other camera IDs already stored |
| `GET /events` | Newest events first. Filters: `camera_id`, `run_id`, `type`, `limit`, `offset` |
| `GET /events/{event_id}` | One event, or 404 |
| `GET /counts` | Time buckets of counts. Default type is `line_crossing`. Filters: `camera_id`, `run_id`, `type`, `bucket_seconds`, `from`, `to` |

Counts use `emitted_at` (real UTC time), not the video clock, because one database can hold more than one run. Each bucket includes `total`, `by_class`, and `by_direction`. Empty minutes between the first and last matching time are returned as zeros.

Interactive docs are at `http://127.0.0.1:8000/docs` while the server is running.

2026-12-29 measurements:

- API tests (`tests/test_api.py`) and count-bucket tests (`tests/test_counts.py`) passed on a temporary SQLite file, with no Redis, model, or video. Full suite: 370 passed, ruff clean.
- Live smoke against the existing `data/events.db`: `/cameras` returned `cctv_main`; `/events?limit=2` returned 2 events; `/counts` totalled 102 line crossings in 15 one-minute buckets (two stored runs).

## Phase 4: dashboard (Step 4.5)

Open `http://127.0.0.1:8000/` after the consumer and API are running:

```powershell
python scripts/store_events.py
python scripts/serve_api.py
```

The page loads recent stored events and count charts, then keeps a WebSocket open. New events appear as soon as they are published to Redis. The API uses its own consumer group, `dashboard`, so it does not take events away from storage. Charts refresh from SQLite, so a chart can lag the live list until the storage consumer writes the row.

If Redis is down, the page and JSON endpoints still work and the live status shows that the bus is unavailable.

2026-12-29 measurements:

- Full suite: 385 passed, ruff clean.
- One published event reached the WebSocket in 18.3 ms and the open dashboard in 19 ms, both under the 2 second check.
- The page listed camera `cctv_main` and drew count charts from the existing `data/events.db`.

## Phase 4: multiple feeds (Step 4.6)

`scripts/run_feeds.py` pretends several cameras are watching the same file. Each camera reads the video in a loop, waits so frames arrive at the source rate, and puts them in a small queue. If the queue is full, the oldest frame is dropped. One detector processes the queues in turn. Each camera still has its own tracker, so IDs do not mix.

```powershell
python scripts/run_feeds.py
```

The sweep starts at 2 feeds and adds one until CPU, RAM, lag, or processed FPS crosses a limit in `configs/pipeline.yaml`. The measured table is written to `outputs/phase4/feeds_report.md`.

2026-12-29 measurement on this PC, 30 s, shared OpenVINO model:

| Feeds | FPS | Mean lag | Max lag | Drops | CPU | RAM | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16.90 | 0.162 s | 0.460 s | 390 | 91.3% | 513 MB | 29 (`cam_1` 14, `cam_2` 15) |

The run stopped at 2 feeds because CPU was 91.3%, above the 90% limit. The sweep did not try 3 feeds.

## Configuration

Paths, thresholds, and the counting line live in `configs/pipeline.yaml`.

| Key | Value used for the measurements |
| --- | --- |
| `video.camera_id` | `cctv_main` (letters, digits, `-` and `_`) |
| `video.path` | `data/traffic stable.mp4` |
| `video.stride` | 2 |
| `video.resize_width` | 960 |
| `video.max_frames` | null |
| `video.time_scale` | 1.30 (real time = video time × 1.30) |
| `detection.weights` | `models/yolo26n_local_openvino_model` |
| `detection.classes` | car, motorcycle, bus, truck, rickshaw, qingqi, van, ambulance |
| `detection.confidence` | 0.25 |
| `detection.imgsz` | 640 |
| `detection.device` | cpu |
| `detection.drop_edge_blobs` | enabled on this camera: drop left-edge boxes with gap ≤ 0.02, bottom ≥ 0.92, area ≥ 0.10 |
| `tracking.high_confidence` | 0.4 |
| `tracking.activation_confidence` | 0.4 |
| `tracking.match_iou` | 0.1 |
| `tracking.min_consecutive_frames` | 2 |
| `tracking.lost_track_seconds` | 2.0 |
| `tracking.short_track_seconds` | 1.0 |
| `counting.line.start` | `[0.55, 0.38]` |
| `counting.line.end` | `[0.45, 0.88]` |
| `counting.directions.positive` | leftward |
| `counting.directions.negative` | rightward |
| `counting.recount_cooldown_seconds` | 1.0 |
| `counting.max_seconds` | 60 |
| `counting.output_video` | `outputs/counting/counted.mp4` |
| `debug.tracking_max_seconds` | 120 |
| `benchmark.frames` | 200 |
| `benchmark.warmup` | 10 |
| `benchmark.match_iou` | 0.5 |
| `calibration.image_points` | 4 corners: far-left, far-right, near-right, near-left (normalized) |
| `calibration.world_points_m` | 4.1 m × 6.3 m road trapezoid |
| `calibration.reference_check.expected_meters` | 1.3 |
| `speed.window_seconds` | 0.4 (real seconds; first reading waits until the window is full) |
| `speed.min_displacement_m` | 0.35 |
| `speed.smoothing_alpha` | 0.50 |
| `speed.speed_limit_kmh` | 60.0 (overspeed events) |
| `wrong_way.road_type` | `two_way` on this camera (`one_way` enables alerts) |
| `wrong_way.lanes` | `far_lane` rightward `[1, 0]`, `near_lane` leftward `[-1, 0]` |
| `wrong_way.min_consecutive_frames` | 5 |
| `events.jsonl_path` | `outputs/phase2/events.jsonl` |
| `events.max_seconds` | 60 |
| `events.output_video` | `outputs/phase2/analyzed.mp4` |
| `event_bus.backend` | `redis` (`memory` needs no server; `kafka` is for the Colab check) |
| `event_bus.redis_url` | `redis://127.0.0.1:6379/0` (`localhost` took about 2 s to connect on this PC, against 16 ms) |
| `event_bus.kafka_bootstrap` | `127.0.0.1:9092` (used only when backend is `kafka`) |
| `event_bus.stream` | `traffic:events` |
| `event_bus.max_length` | 10000 |
| `event_bus.publish_retry_seconds` | 10 |
| `event_storage.backend` | `sqlite` (`timescale` is for the Colab check) |
| `event_storage.db_path` | `data/events.db` |
| `event_storage.timescale_url` | `postgresql://traffic@127.0.0.1:5432/traffic` (used only when backend is `timescale`) |
| `event_storage.group` | `storage` |
| `event_storage.consumer` | `storage-1` (keep fixed: pending events belong to this name) |
| `event_storage.batch_size` | 100 events per transaction at most |
| `event_storage.block_ms` | 1000 |
| `event_storage.retry_seconds` | 5 |
| `api.host` | `127.0.0.1` |
| `api.port` | 8000 |
| `api.default_limit` | 50 events per `/events` page |
| `api.max_limit` | 200 |
| `api.default_bucket_seconds` | 60 |
| `api.dashboard_group` | `dashboard` (must differ from `event_storage.group`) |
| `api.dashboard_consumer` | `dashboard-1` (keep fixed: pending live reads belong to this name) |
| `api.live_block_ms` | 1000 |
| `api.recent_event_limit` | 50 |
| `feeds.start_count` | 2 |
| `feeds.max_count` | 8 |
| `feeds.queue_size` | 2 (drop the oldest frame when full) |
| `feeds.run_seconds` | 30 |
| `feeds.sample_seconds` | 1.0 |
| `feeds.camera_prefix` | `cam` (`cam_1`, `cam_2`, ...) |
| `feeds.max_cpu_percent` | 90 (system CPU) |
| `feeds.max_ram_mb` | 6000 |
| `feeds.max_lag_s` | 2.0 |
| `feeds.min_fps_ratio` | 0.5 of paced input |
| `soak.duration_seconds` | 3600 |
| `soak.sample_seconds` | 10 |
| `soak.warmup_seconds` | 300 |
| `soak.compare_window_seconds` | 600 |
| `soak.max_rss_rise_mb` | 80 |
| `soak.max_rss_rise_percent` | 10 |
| `soak.report_path` | `outputs/phase4/soak_report.md` |
| `profile.seconds` | 60 |
| `profile.warmup_frames` | 10 |
| `profile.stream` | `traffic:profile` (must differ from `event_bus.stream`) |
| `profile.db_path` | `outputs/phase5/profile_events.db` |
| `profile.report_path` | `outputs/phase5/profile_report.md` |
| `tensorrt.spend_cap_usd` | 0 |
| `tensorrt.host` | `colab_free` |
| `tensorrt.weights` | `models/yolo26n_local.pt` |
| `tensorrt.engine` | `models/yolo26n_local_fp16.engine` (Colab GPU only) |
| `tensorrt.max_batch` | 8 |
| `tensorrt.batch_sizes` | 1, 2, 4, 8 |
| `backends.spend_cap_usd` | 0 |
| `backends.host` | `colab_free` |
| `backends.pack_dir` | `outputs/phase5/backends_pack` |
| `backends.report_path` | `outputs/phase5/backends_report.md` |
| `load_test.spend_cap_usd` | 0 |
| `load_test.host` | `colab_free` |
| `load_test.feed_counts` | 10, 25, 50, 100 |
| `load_test.max_batch` | 8 |
| `load_test.start_workers` | 1 |
| `load_test.max_workers` | 2 |
| `load_test.report_path` | `outputs/phase5/load_test_report.md` |
| `load_test.pack_dir` | `outputs/phase5/load_test_pack` |

Evaluation ground truth (not loaded by the main pipeline): `configs/eval_speed.yaml`, `configs/eval_wrong_way.yaml`.

Change the line or lane polygons in the YAML if the camera view changes. Coordinates are fractions from 0 to 1, so geometry stays aligned when `resize_width` changes. Re-calibrate road meters with `python scripts/calibrate_road.py --save`.

## Known limitations

- The fine-tuned model can name rickshaw. Qingqi is also a class, but AP is low and false Qingqi boxes are common. On this CCTV view, large left-edge Qingqi/truck boxes on the pole are dropped by `detection.drop_edge_blobs` before tracking. The parked CCTV van is usually labelled bus, and van almost never fires at confidence 0.25. Ambulance has no train boxes yet.
- A detector label can flicker between bus, truck, and car on the same vehicle. Counting uses the majority label of the track, which reduces but does not remove that error.
- ByteTrack can split one vehicle into two IDs, or reuse an ID. The van double count is an example.
- A box that jitters across the line and back within `counting.recount_cooldown_seconds` (1.0 s) is ignored; slower oscillations past 1.0 s could still count the opposite direction once.
- About half of the track IDs lasted under 1 second. Many of those are short fragments, not separate vehicles that crossed the line.
- OpenVINO’s first call is several seconds because the graph is compiled. Timed FPS excludes that warmup.
- End-to-end counting on this PC was 12.0 FPS with the pretrained model. After the Phase 3.5 switch, the 2026-12-29 counting run was 6.7 FPS and the 60 s analysis run was 11.3 FPS, both below the camera’s 30 FPS.
- The counting line, lane polygons, and road homography are specific to this camera view.
- Speed uses box bottom-centers and is trusted only inside the calibrated quad. A vehicle whose bottom sits outside that quad gets no km/h reading. On the 2026-12-22 real-clock eval, 5/5 vehicles scored with median **1.01 km/h** abs error.
- This CCTV clip is 1.30× sped up. Durations and speeds use `video.time_scale`; event timestamps stay on the video clock so they still match the player.
- Wrong-way alerts apply to one-way roads. This camera is two-way, so `wrong_way.road_type: two_way` keeps opposite-direction travel legal and writes no wrong-way events.
- Dashboard charts read SQLite, so they can lag the live event list by the storage consumer delay.
- If the API is down when events are published, those events still reach SQLite through the storage consumer. They appear on the dashboard after a refresh, not as live WebSocket rows.
- Memurai writes events to disk about once per second (`appendonly yes`, `appendfsync everysec`), so a server crash can lose roughly the last second of events that were not stored yet.
- Events that the pipeline could not publish are only in the JSONL file, not in SQLite.
- If the consumer is off while more than `event_bus.max_length` events arrive, the oldest are lost.
- Two paced feeds already use about 91% CPU on this PC with one shared OpenVINO model. A third feed was not measured because the 2-feed run crossed `feeds.max_cpu_percent`.
- The 2026-12-31 CPU profile ran at 5.0 FPS. Inference took 148.84 ms mean and 439.72 ms p95 on that run, so later stages have little room until inference is faster.
- TensorRT engines are built for one GPU model. The 5.2 engine is meant for a free Colab GPU and will not replace the local OpenVINO demo on this PC.
- On the 2026-12-31 T4 run, TensorRT batch 4 mean latency was 94.79 ms while the median was 16.12 ms. That mean is not a stable batch-4 rate.
- The 5.4 load test cannot run on this PC. On the 2027-01-01 T4 run, 10 feeds stayed healthy. 25, 50 and 100 feeds dropped 65–87% of frames while GPU mean stayed 15.8–24.5%. The 2-worker retry at 25 feeds was slower than 1 worker.
- The published demo blur can miss tiny, distant, or occluded faces and plates. It is a publish step, not part of counting.

## Tests

```powershell
python -m pytest -q
python -m ruff check src tests scripts
```

Homography, counting line, speed estimator, wrong-way detector, event recorder, count buckets, the read-only API, the dashboard WebSocket, looped frame reading, the drop-oldest queue, saturation limits, finished-track expiry, soak RSS comparison, profile stage timing, cross-stream batch splitting, load-test worker rules, privacy box blur, and Phase 5 report parsers are covered by unit tests that do not load YOLO or open a video file. Integration scripts (`analyze_video.py`, `run_feeds.py`, `soak_demo.py`, `profile_pipeline.py`, `evaluate_*.py`, `make_demo_video.py`) need the sample clip and weights locally. TensorRT export, benchmark, and the 5.4 load test need a Colab GPU.

## Layout

```
configs/pipeline.yaml
configs/eval_speed.yaml
configs/eval_wrong_way.yaml
docs/phase-1.md ... docs/phase-5.md
scripts/check_setup.py
scripts/read_video.py
scripts/detect_samples.py
scripts/export_openvino.py
scripts/benchmark_backends.py
scripts/track_video.py
scripts/count_video.py
scripts/calibrate_road.py
scripts/project_debug.py
scripts/evaluate_speed.py
scripts/evaluate_wrong_way.py
scripts/analyze_video.py
scripts/watch_events.py
scripts/store_events.py
scripts/serve_api.py
scripts/run_feeds.py
scripts/start_demo.py
scripts/soak_demo.py
scripts/profile_pipeline.py
scripts/export_tensorrt.py
scripts/benchmark_tensorrt.py
scripts/prepare_tensorrt_pack.py
scripts/prepare_backends_pack.py
scripts/check_backends.py
scripts/run_backends_check.py
scripts/run_load_test.py
scripts/prepare_load_test_pack.py
scripts/write_phase5_charts.py
scripts/make_demo_video.py
src/traffic/ingest/
src/traffic/pipeline/   # shared-detector multi-feed runner, stage profiler, and write-up charts
src/traffic/privacy/    # face and plate blur for published clips
src/traffic/detection/
src/traffic/tracking/
src/traffic/analytics/   # line, counter, homography, speed, wrong_way, topdown, draw
src/traffic/events/      # models, recorder, JSONL writer, event bus (memory, Redis), publisher, consumer, SQLite store
src/traffic/api/         # FastAPI read endpoints, count buckets, and dashboard
tests/
data/          gitignored
models/        gitignored
outputs/       gitignored
```

## Roadmap

Done:

- Phase 5.1: CPU stage profile. Bottleneck is inference.
- Phase 5.2: TensorRT FP16 on a free Colab T4. See `docs/colab_tensorrt.md`.
- Phase 5.3: Kafka and TimescaleDB passed the shared tests on a free Colab CPU. See `docs/colab_backends.md`.
- Phase 5.4: GPU load test on a free Colab T4. See `docs/colab_load_test.md`.
- Phase 5.5: README write-up, benchmark charts, cost per 100 feeds, and a blurred 2-minute demo clip.

Not implemented yet:

- None. Phase 5 is complete.

## Privacy

Debug frames and videos can show faces and number plates. Blur those before publishing any image or clip. The 2-minute demo uses YuNet for faces and a dedicated plate detector, then Gaussian-blurs those boxes. Generated outputs stay in `outputs/`, which is gitignored.

## License

No license file is in the repository yet.
