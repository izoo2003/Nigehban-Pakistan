"""Run the Phase 5.3 backend tests and write a pass/fail report."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = (
    "tests/test_event_bus.py",
    "tests/test_store.py",
    "tests/test_consumer.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    config = load_config(parse_args().config)
    report_path = config.backends.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        *TEST_FILES,
    ]
    logger.info("Running %s", " ".join(command))
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    status = "passed" if completed.returncode == 0 else "failed"
    report_path.write_text(
        "# Phase 5.3 backends check\n\n"
        f"- **status:** {status}\n"
        f"- **exit_code:** {completed.returncode}\n"
        f"- **command:** `{' '.join(command)}`\n\n"
        "```text\n"
        f"{output.rstrip()}\n"
        "```\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s", report_path)
    print(output, end="")
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
