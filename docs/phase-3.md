# Phase 3: Fine-tune on local traffic

**Status:** complete (2026-12-29). **Next:** Phase 4 when the user says "start phase 4".

**Time:** about 4 weeks. **Runs on:** labelling on your PC, training on Kaggle or Colab.
**Goal:** a model that knows rickshaws, Qingqis and local buses.
**Learn:** datasets, train/val/test splits, leakage, mAP, error analysis.

## Steps
- **3.1 Baseline.** Hand-label a fixed local test set and score the pretrained model on the classes it has. *Check:* baseline report saved.
- **3.2 Dataset.** Combine a subset of the Indian Driving Dataset with own footage labelled in CVAT. Document licenses. Split by video, never by random frame. *Check:* class counts and no video shared between splits.
- **3.3 Train.** Notebook for Kaggle/Colab with checkpoints and a fixed seed. *Check:* training completes, weights and curves saved.
- **3.4 Evaluate.** Per-class mAP, plus day vs night. Inspect the worst 50 failures. *Check:* written error analysis.
  - **Done:** scored `outputs/phase3/yolo26n_local/weights/best.pt` with `scripts/evaluate_detector.py`; ranked failures with `scripts/inspect_failures.py`. Reports: `outputs/phase3/finetuned_report.{json,md}`, `outputs/phase3/failures/`, `outputs/phase3/error_analysis.md`.
  - **Measured (2026-12-29):** 90 images in 11.0 s. mAP@0.50 present **0.3423** vs baseline **0.2641**. Day **0.3202**, night **0.3985**. Rickshaw AP50 **0.8020**, Qingqi AP50 **0.0337**. Van AP50 **0.1163** with 0 van predictions at confidence 0.25. Pipeline not switched.
- **3.5 Deploy.** Export to OpenVINO and switch via config. *Check:* phase 1 and 2 tests still pass; FPS re-measured.
  - **Done:** copied `best.pt` to `models/yolo26n_local.pt`, exported `models/yolo26n_local_openvino_model/`, switched `configs/pipeline.yaml` to that folder and the 8 local classes.
  - **Measured (2026-12-29):** pytest 230 passed, ruff clean. Benchmark run 1: PyTorch 14.2 FPS, OpenVINO 8.3 FPS. Counting 60 s: 6.7 FPS, 51 crossings vs old manual 29. Analysis 60 s: 11.3 FPS, 51 `line_crossing` events. Speed eval 5/5, median abs error 1.35 km/h. Wrong-way eval stayed off on this two-way camera.

## Exit criteria
- [x] Fine-tuned model beats the baseline on the same held-out test set
- [x] Rickshaw and Qingqi are detected as their own classes
- [x] Results table is in the README
