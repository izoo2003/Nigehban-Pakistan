# Phase 3 dataset sources and licenses

This note records where the local Phase 3 images come from. It is not legal advice. Keep the original source terms with any copy used for training.

## Own footage

- `data/traffic stable.mp4`: local CCTV clip used only as the day **test** video.
- `data/New Traffic.mp4`: local daytime compilation used only as a **train** video.
- These files stay on this machine. Do not publish raw frames that show readable faces or number plates.

## Safe Drive dashcam frames

- Path: `data/Safe Drive Dataset/Dashcam Footage`
- About 3,302 numbered JPEG frames with Pascal VOC XML labels.
- Night ID ranges `16778-17061` and `18537-18609` are held out for the **test** set.
- Ranges `17832-17970` and `18268-18390` are held out for **validation**.
- Range `18391-18536` is unused buffer beside the second night test range.
- Remaining IDs are **train**.
- Use and redistribution follow the terms of the Safe Drive / local dashcam source as stored on this PC. Do not upload the raw set to a public repo.

## Indian Driving Dataset (IDD)

- IDD Detection is **not** downloaded onto this PC. The official archive is about 22.8 GB, and this machine does not have that free space.
- A subset will be added later on Kaggle or Colab for step 3.3.
- Download requires an account at [idd.insaan.iiit.ac.in](https://idd.insaan.iiit.ac.in/) and acceptance of the IIIT license shown before download.
- IDD uses names such as `autorickshaw`. Any later conversion must map those names onto the 8-class list in `configs/phase3.yaml` and must keep IDD sequences out of the local test set.

## Split rule

Train, validation, and test never share a video or a dashcam ID range. Nearby dashcam frames stay in the same split.
