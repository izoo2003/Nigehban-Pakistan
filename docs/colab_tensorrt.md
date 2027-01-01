# Phase 5.2 Colab TensorRT

This PC has no NVIDIA GPU. Step 5.2 builds a TensorRT FP16 engine on a free Colab GPU, then measures throughput and accuracy against the Phase 3 model.

Spending cap: **$0**. Use the free Colab GPU only. If Colab assigns no GPU, stop and retry later. Do not switch to a paid runtime.

The local demo stays on OpenVINO CPU. A TensorRT engine is tied to the GPU model and TensorRT version that built it. A Colab T4 engine will not run on this Windows PC.

## Build the pack

On this PC:

```text
python scripts/prepare_tensorrt_pack.py
```

That writes `outputs/phase5/colab_pack/` and `outputs/phase5/colab_pack.zip`. The zip contains:

- `models/yolo26n_local.pt`
- the frozen 90-frame test set
- `data/traffic stable.mp4` for the throughput clip
- timing frames from that clip
- `src/`, `scripts/`, `configs/`

Keep the zip private. The frames can show faces and number plates.

Create a private Google Drive folder named `nigehban-phase5` and upload:

- `outputs/phase5/colab_pack.zip`
- `notebooks/phase5_tensorrt_colab.ipynb`

## Run

1. Open the notebook in Colab.
2. Runtime → Change runtime type → GPU. Prefer a free T4.
3. Run all cells and allow Drive access when asked.
4. Keep the tab open until export, timing, and evaluation finish.
5. Disconnect the runtime when the notebook ends.

The notebook stops if CUDA is missing. It exports with `format="engine"`, `quantize=16`, `dynamic=True`, `batch=8`, `imgsz=640`.

If a cell fails with `No module named 'supervision'`, the runtime is missing tracker packages. Keep the same runtime so the TensorRT engine is not lost, then run:

```text
%pip install supervision==0.34.0 trackers==2.7.1
```

After that, re-run only the failed cell. Do not restart the runtime and do not export again.

## Download

Copy these files back to this PC:

- `outputs/phase5/tensorrt_report.md`
- `outputs/phase5/tensorrt_eval.json`
- `outputs/phase5/tensorrt_eval.md`
- `models/yolo26n_local_fp16.engine` only if you want to keep the Colab engine. It will not run here.

Do not point `configs/pipeline.yaml` `detection.weights` at the engine. The local demo stays on `models/yolo26n_local_openvino_model`.

## Measured 2026-12-31

Free Colab Tesla T4. Reports are in `outputs/phase5/phase5_tensorrt/`.

- `.pt` batch 1: 12.01 ms mean, 83.2 images/s
- TensorRT FP16 batch 1: 5.51 ms mean, 181.2 images/s
- TensorRT FP16 batch 8: 27.17 ms mean, 294.4 images/s
- Test-set mAP@0.50 present: 0.3424 vs Phase 3 0.3423

Disconnect the Colab runtime after the reports are copied.
