"""Serve stored traffic events over HTTP. Read-only; does not load a model."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn

from traffic.api.app import create_app
from traffic.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    config = load_config(parse_args().config)
    db_path = config.event_storage.db_path
    try:
        app = create_app(config)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    except sqlite3.Error as exc:
        sys.exit(f"Could not read {db_path}: {exc}")
    logger.info(
        "Serving dashboard and events from %s on http://%s:%s",
        db_path,
        config.api.host,
        config.api.port,
    )
    uvicorn.run(app, host=config.api.host, port=config.api.port, log_level="info")


if __name__ == "__main__":
    main()
