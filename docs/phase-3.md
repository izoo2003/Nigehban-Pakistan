# Phase 3: Fine-tune on local traffic
**Time:** about 4 weeks. **Runs on:** labelling on your PC, training on Kaggle or Colab.
**Goal:** a model that knows rickshaws, Qingqis and local buses.
**Learn:** datasets, train/val/test splits, leakage, mAP, error analysis.

## Steps
- **3.1 Baseline.** Hand-label a fixed local test set and score the pretrained model on the classes it has. *Check:* baseline report saved.
- **3.2 Dataset.** Combine a subset of the Indian Driving Dataset with own footage labelled in CVAT. Document licenses. Split by video, never by random frame. *Check:* class counts and no video shared between splits.
- **3.3 Train.** Notebook for Kaggle/Colab with checkpoints and a fixed seed. *Check:* training completes, weights and curves saved.
- **3.4 Evaluate.** Per-class mAP, plus day vs night. Inspect the worst 50 failures. *Check:* written error analysis.
- **3.5 Deploy.** Export to OpenVINO and switch via config. *Check:* phase 1 and 2 tests still pass; FPS re-measured.

## Exit criteria
- [ ] Fine-tuned model beats the baseline on the same held-out test set
- [ ] Rickshaw and Qingqi are detected as their own classes
- [ ] Results table is in the README
