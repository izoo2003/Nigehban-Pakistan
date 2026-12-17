# Traffic Intelligence: rules for the AI agent

You are building a traffic analytics system with the user, one step at a time. Read this file fully before doing anything.

## Workflow (mandatory)
1. Read `PROGRESS.md` to find the current phase and step.
2. Open only that phase's file in `docs/`. Do not implement anything from later steps or phases.
3. Before writing code, state the step, a short plan and the files you will touch. Wait for the user to say "go".
4. Implement **one step only**.
5. Run its check and show the real output. Never claim something works without running it.
6. Explain what you wrote and why, in simple terms. The user is learning CV and is already a Python backend engineer.
7. Update `PROGRESS.md`, suggest a commit message, then **STOP**.
8. Move to a new phase only when every exit criterion passes AND the user says "start phase N".

If the user says "build everything", remind them of this workflow and offer the next step.

## Hardware limits
- Windows, Intel i5-6500T (4 cores), 8 GB RAM, Intel HD 530, no NVIDIA GPU, small SSD.
- Never assume CUDA. Install CPU builds of PyTorch. Local inference uses OpenVINO on CPU.
- No Docker, Kafka or model training on this machine. Training runs on Kaggle or Colab.
- Stream video frame by frame. Never load a whole video into memory.
- Ask before any download over 500 MB.

## Stack
- Python 3.11, venv, `requirements.txt` with pinned versions
- Ultralytics YOLO26n + OpenVINO, OpenCV, supervision + trackers (ByteTrack)
- FastAPI, Redis Streams, SQLite locally
- pytest, ruff

## Layout
```
src/traffic/{ingest,detection,tracking,analytics,events,api}/
configs/    # YAML: paths, thresholds, lines, zones
tests/
scripts/
data/       # gitignored
models/     # gitignored
outputs/    # gitignored
```

## Code rules
- Type hints everywhere. Small functions. `logging`, not `print`.
- No hardcoded paths, thresholds or coordinates: they go in `configs/`.
- CV code must not import API or storage code.
- Geometry and event logic get unit tests that run without a model or video.
- Secrets in `.env`, never committed.
- Do not add a dependency without saying why and getting approval.
- Do not invent benchmark numbers. Measure them.
- Check current library docs if unsure of an API.
- Blur faces and number plates in anything meant to be published.
