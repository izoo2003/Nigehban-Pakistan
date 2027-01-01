# Phase 5.3 Colab Kafka and TimescaleDB

This PC must not run Kafka or Docker. Step 5.3 adds Kafka and TimescaleDB behind the existing event interfaces, then checks that the shared tests pass on those backends.

Spending cap: **$0**. Use a free Colab **CPU** runtime. A GPU is not needed. If Colab asks you to pay, stop.

The local demo stays on Redis and SQLite. Do not point `configs/pipeline.yaml` at Kafka or TimescaleDB on this PC.

## Build the pack

On this PC:

```text
python scripts/prepare_backends_pack.py
```

That writes `outputs/phase5/backends_pack/` and `outputs/phase5/backends_pack.zip`. The zip contains source, tests, scripts, and configs. It does not contain the video or the model.

Create a private Google Drive folder named `nigehban-phase5` and upload:

- `outputs/phase5/backends_pack.zip`
- `notebooks/phase5_backends_colab.ipynb`

## Run

1. Open the notebook in Colab.
2. Runtime → Change runtime type → **CPU**. Do not pick a paid runtime.
3. Run all cells and allow Drive access when asked.
4. Keep the tab open until the tests finish and the report is copied to Drive.
5. Runtime → Disconnect and delete runtime.

If the setup cell fails, read the printed log. Rebuild the pack on the PC after any script fix, then upload the new zip. Kafka 3.9 must start from `config/kraft/server.properties`. The Timescale GPG step must use `gpg --batch --yes`; Colab has no `/dev/tty`.

The notebook installs Java, Kafka KRaft, PostgreSQL, and TimescaleDB, then runs the shared bus and store tests.

## Download

Copy this file back to this PC:

- `outputs/phase5/backends_report.md`

5.3 is complete only after that report shows the Kafka and Timescale tests passed.

## Measured 2026-12-31

Free Colab CPU re-run after the Kafka pending-drop fix. `outputs/phase5/backends_report.md`:

```text
75 passed, 22 skipped in 48.01s
```

Exit code 0. The 22 skips are Redis tests. The local demo stays on Redis and SQLite. Disconnect the Colab runtime after the report is copied.
