# Phase 3.3 Kaggle training

This note is kept for reference. The current 3.3 run uses Colab. See [colab_train.md](colab_train.md).

This PC does not train. Step 3.3 fine-tunes YOLO26n with a fixed seed, then saves checkpoints and curves.

## What to upload

Build the pack on this PC:

```text
python scripts/prepare_kaggle_pack.py
```

That writes `data/phase3/kaggle/` with train and val images only. The frozen test set is not in the pack.

Create a **private** Kaggle dataset from that folder. Do not make it public. The frames can show faces and number plates.

Also upload `models/yolo26n.pt` as a private Kaggle dataset, or attach the file to the notebook. The starting weights must match the 3.1 baseline.

## Run

1. Open [notebooks/phase3_train_kaggle.ipynb](../notebooks/phase3_train_kaggle.ipynb) on Kaggle.
2. Turn on a GPU.
3. Attach the private dataset pack and the starting weights.
4. Run all cells.

The notebook uses:

- seed `42`
- `imgsz` 640
- 50 epochs, patience 15, batch 16

Ultralytics writes `best.pt`, `last.pt`, `results.csv`, and `results.png` under `/kaggle/working/phase3_train/yolo26n_local`.

Download those files back to this PC before step 3.4. Do not evaluate on the test set inside this training notebook.

## Limits of this first run

- Ambulance: a van is `ambulance` only when it has a red/blue alarm light bar on the roof. Body color does not matter. This pack has 0 ambulance train boxes, so the model cannot learn that class yet.
- Val currently has only car, motorcycle, and rickshaw.
- IDD is not in this pack. After you accept the IIIT license, a later pass can add an IDD train subset. Map names such as `autorickshaw` onto the 8-class list in `configs/phase3.yaml`. Keep IDD sequences out of the local test set.
