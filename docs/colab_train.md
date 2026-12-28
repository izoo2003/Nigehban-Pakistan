# Phase 3.3 Colab training

This PC does not train. Step 3.3 fine-tunes YOLO26n on Google Colab with a fixed seed, then saves checkpoints and curves.

Kaggle is not required for this run.

## What to upload

The pack is already built at `data/phase3/kaggle/`. If you need to rebuild it:

```text
python scripts/prepare_kaggle_pack.py
```

Then zip that folder. The zip must stay private. The frames can show faces and number plates.

Create a private Google Drive folder named `nigehban-phase3` and upload:

- `data/phase3/kaggle.zip`
- `models/yolo26n.pt`
- `notebooks/phase3_train_colab.ipynb`

The starting weights must match the 3.1 baseline. Do not upload the frozen test set.

## Run

1. Open [notebooks/phase3_train_colab.ipynb](../notebooks/phase3_train_colab.ipynb) in Colab.
2. Runtime → Change runtime type → GPU.
3. Run all cells and allow Drive access when asked.
4. Keep the Colab tab open until training finishes.

The notebook uses:

- seed `42`
- `imgsz` 640
- 50 epochs, patience 15, batch 16

It copies the zip onto the Colab disk, trains there, then writes `best.pt`, `last.pt`, `results.csv`, and `results.png` to `MyDrive/nigehban-phase3/phase3_train/yolo26n_local`.

Download those files back to this PC before step 3.4. Do not evaluate on the test set inside this training notebook.

Free Colab does not always give a GPU. If the first cell reports that CUDA is missing, stop and try again later. Do not train on this PC.

## Limits of this first run

- Ambulance: a van is `ambulance` only when it has a red/blue alarm light bar on the roof. Body color does not matter. This pack has 0 ambulance train boxes, so the model cannot learn that class yet.
- Val currently has only car, motorcycle, and rickshaw.
- IDD is not in this pack. After you accept the IIIT license, a later pass can add an IDD train subset on Colab. Map names such as `autorickshaw` onto the 8-class list in `configs/phase3.yaml`. Keep IDD sequences out of the local test set.
