# Phase 5.4 Colab GPU load test

This PC has no NVIDIA GPU. Step 5.4 rebuilds the TensorRT FP16 engine on a free Colab GPU, then measures 10, 25, 50 and 100 simulated feeds.

Spending cap: **$0**. Use the free Colab GPU only. If Colab assigns no GPU, stop and retry later. Do not switch to a paid runtime.

The local demo stays on OpenVINO CPU. A TensorRT engine is tied to the GPU model that built it.

The check for each feed count is: p95 latency, dropped frames, and GPU use. The runner starts with one worker. It adds a second worker only when a level is behind and mean GPU use is still below `load_test.gpu_idle_percent`. Triton and DeepStream stay off unless that measured profile later shows the TensorRT batch path cannot keep the GPU busy.

Simulated feeds share one paced decode of `data/traffic stable.mp4` per worker, then each feed gets its own frame copy, queue, and tracker. Free Colab has few CPU cores, so decoding the same clip once per camera would starve the GPU. TensorRT calls are padded to batch 8 so the engine keeps one input shape.

## Build the pack

On this PC:

```text
python scripts/prepare_load_test_pack.py
```

Rebuild this pack after any 5.4 code or config fix, then upload the new zip. That writes `outputs/phase5/load_test_pack/` and `outputs/phase5/load_test_pack.zip`. The zip contains:

- `models/yolo26n_local.pt`
- `data/traffic stable.mp4`
- `src/`, `scripts/`, `configs/`

Keep the zip private. The clip can show faces and number plates.

Create a private Google Drive folder named `nigehban-phase5` and upload:

- `outputs/phase5/load_test_pack.zip`
- `notebooks/phase5_load_test_colab.ipynb`

## Run

1. Open the notebook in Colab.
2. Runtime → Change runtime type → GPU. Prefer a free T4.
3. Run all cells and allow Drive access when asked.
4. Keep the tab open until export and all four feed counts finish. A retry with two workers can add another 30 s run.
5. Disconnect the runtime when the notebook ends.

The notebook stops if CUDA is missing. It exports with the same 5.2 settings: `format="engine"`, `quantize=16`, `dynamic=True`, `batch=8`, `imgsz=640`.

If a cell fails with `No module named 'supervision'`, keep the same runtime, then run:

```text
%pip install supervision==0.34.0 trackers==2.7.1 psutil==7.2.2
```

After that, re-run only the failed cell. Do not restart the runtime unless the engine is gone.

## Download

Copy this file back to this PC:

- `outputs/phase5/load_test_report.md`

Do not point `configs/pipeline.yaml` `detection.weights` at the engine. The local demo stays on `models/yolo26n_local_openvino_model`.

5.4 is complete only after that report has measured p95 latency, dropped frames, and GPU use for 10, 25, 50 and 100 feeds.
