# New Traffic train labels

Step 3.2 labelled the 60 sampled frames from `data/New Traffic.mp4`. The extractor writes those frames to `data/phase3/train/images/new_traffic_day_*.jpg`. The matching YOLO files are in `data/phase3/train/labels/`.

The labels were drafted, then corrected from overlay review. They were accepted on 2026-12-28. Overlays are in `outputs/phase3/new_traffic_draft/`. The review note is `outputs/phase3/new_traffic_label_review.md`.

## Class order

Keep `data/phase3/train/classes.txt` in this exact order:

- `car`
- `motorcycle`
- `bus`
- `truck`
- `rickshaw`
- `qingqi`
- `van`
- `ambulance`

## Labelling rules used

1. Draw one box per clearly visible vehicle. Skip tiny distant blobs.
2. A large passenger vehicle such as an SUV is `car`. A Suzuki-style van is `van`.
3. Rickshaw: enclosed cabin with doors. A driver sitting in front does not make it a Qingqi. Size can be small.
4. Qingqi: open / no doors, usually larger.

If these labels need a later edit, CVAT can still be used: upload the same frames, keep the class order above, export YOLO 1.1, and replace the `.txt` files in `data/phase3/train/labels/`.

Do not put any `traffic stable.mp4` frame into this train set. That clip is the frozen test video.
