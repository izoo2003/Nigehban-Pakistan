# Label New Traffic frames in CVAT

Step 3.2 still needs hand labels for `data/New Traffic.mp4`. The extractor writes sampled frames to `data/phase3/train/images/new_traffic_day_*.jpg`. Empty YOLO files are placeholders only.

## Setup

1. Create a CVAT task and upload the `new_traffic_day_*.jpg` images.
2. Add labels in this exact order:
   - `car`
   - `motorcycle`
   - `bus`
   - `truck`
   - `rickshaw`
   - `qingqi`
   - `van`
   - `ambulance`
3. Draw one box per clearly visible vehicle. Skip tiny distant blobs.
4. A large passenger vehicle such as an SUV is `car`. A Suzuki-style van is `van`. An orange Qingqi is `qingqi`, not `rickshaw`.

## Export

1. Export **YOLO 1.1**.
2. Copy the `.txt` files into `data/phase3/train/labels/`, replacing the empty placeholders.
3. Keep `data/phase3/train/classes.txt` in the same 8-class order.

Do not put any `traffic stable.mp4` frame into this train task. That clip is the frozen test video.
