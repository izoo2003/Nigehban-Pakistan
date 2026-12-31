"""Run the single-camera demo for a wall-clock soak and record process RSS."""

from __future__ import annotations

import argparse
import logging
import signal
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import start_demo as demo

from traffic.config import PipelineConfig, SoakConfig, load_config
from traffic.pipeline.soak import (
    RssSample,
    rss_growth_reasons,
    summarise_rss,
    write_report,
    write_samples,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MEMURAI_NAMES = {"memurai.exe", "memurai", "redis-server.exe", "redis-server"}
MB = 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument(
        "--duration",
        default=None,
        type=float,
        help="Override soak.duration_seconds, for a short smoke run.",
    )
    parser.add_argument(
        "--warmup",
        default=None,
        type=float,
        help="Override soak.warmup_seconds.",
    )
    parser.add_argument(
        "--compare-window",
        default=None,
        type=float,
        help="Override soak.compare_window_seconds.",
    )
    return parser.parse_args()


def soak_settings(config: PipelineConfig, args: argparse.Namespace) -> SoakConfig:
    soak = config.soak
    duration = soak.duration_seconds if args.duration is None else args.duration
    warmup = soak.warmup_seconds if args.warmup is None else args.warmup
    window = (
        soak.compare_window_seconds
        if args.compare_window is None
        else args.compare_window
    )
    if duration <= 0:
        raise SystemExit(f"--duration must be > 0, got {duration!r}")
    if warmup < 0:
        raise SystemExit(f"--warmup must be >= 0, got {warmup!r}")
    if window <= 0:
        raise SystemExit(f"--compare-window must be > 0, got {window!r}")
    if warmup + 2 * window > duration:
        raise SystemExit(
            "soak duration must cover warmup plus two compare windows: "
            f"duration {duration}, warmup {warmup}, window {window}"
        )
    return replace(
        soak,
        duration_seconds=float(duration),
        warmup_seconds=float(warmup),
        compare_window_seconds=float(window),
    )


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def sqlite_event_count(db_path: Path) -> int:
    if not db_path.is_file():
        return 0
    uri = db_path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        row = connection.execute("SELECT COUNT(*) FROM events").fetchone()
        return 0 if row is None else int(row[0])
    finally:
        connection.close()


def tree_rss_mb(pid: int) -> float:
    total = 0.0
    for proc in demo.process_tree(pid):
        try:
            total += proc.memory_info().rss / MB
        except psutil.NoSuchProcess:
            continue
    return total


def memurai_rss_mb() -> float:
    total = 0.0
    found = False
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info["name"] or "").lower()
            if name in MEMURAI_NAMES:
                total += proc.memory_info().rss / MB
                found = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not found:
        raise RuntimeError("Memurai process was not found")
    return total


def sample_rss(
    pipeline: demo.Child, store: demo.Child, api: demo.Child, elapsed_s: float
) -> RssSample:
    return RssSample(
        elapsed_s=elapsed_s,
        rss_mb={
            "analyze_video": tree_rss_mb(pipeline.process.pid),
            "store_events": tree_rss_mb(store.process.pid),
            "serve_api": tree_rss_mb(api.process.pid),
            "memurai": memurai_rss_mb(),
        },
    )


def api_ok(base_url: str) -> bool:
    home = demo.fetch(f"{base_url}/")
    cameras = demo.fetch(f"{base_url}/cameras")
    counts = demo.fetch(f"{base_url}/counts")
    return (
        home is not None
        and cameras is not None
        and counts is not None
        and home[0] == 200
        and cameras[0] == 200
        and counts[0] == 200
    )


def children_alive(children: list[demo.Child]) -> str | None:
    for child in children:
        if not demo.child_running(child):
            return f"{child.name} exited with code {child.process.poll()}"
    return None


def run_soak(
    config_path: Path, config: PipelineConfig, soak: SoakConfig
) -> int:
    children: list[demo.Child] = []
    db_path = resolve_path(config.event_storage.db_path)
    report_path = resolve_path(soak.report_path)
    samples_path = resolve_path(soak.samples_path)
    host = config.api.host
    port = config.api.port
    base_url = f"http://{host}:{port}"
    samples: list[RssSample] = []
    events_before = 0
    events_after = 0
    reasons: list[str] = []
    elapsed = 0.0

    try:
        demo.ensure_redis(config)
        if demo.port_in_use(host, port):
            raise SystemExit(f"{base_url} is already in use. Stop that process, then retry.")

        store = demo.start_script("store_events.py", config_path)
        children.append(store)
        demo.wait_for_database(db_path, store)
        events_before = sqlite_event_count(db_path)

        api = demo.start_script("serve_api.py", config_path)
        children.append(api)
        demo.wait_for_api(base_url, api)

        pipeline = demo.start_script(
            "analyze_video.py",
            config_path,
            extra_args=["--soak", "--wall-seconds", str(soak.duration_seconds)],
        )
        children.append(pipeline)
        logger.info(
            "Soak is running for %.1f s. Sampling RSS every %.1f s.",
            soak.duration_seconds,
            soak.sample_seconds,
        )

        started = time.monotonic()
        next_sample = started
        deadline = started + soak.duration_seconds
        while True:
            dead = children_alive(children)
            if dead is not None:
                reasons.append(dead)
                break
            now = time.monotonic()
            elapsed = now - started
            if now >= next_sample:
                samples.append(sample_rss(pipeline, store, api, elapsed))
                logger.info(
                    "t=%.0f s RSS MB pipeline=%.1f store=%.1f api=%.1f memurai=%.1f",
                    elapsed,
                    samples[-1].rss_mb["analyze_video"],
                    samples[-1].rss_mb["store_events"],
                    samples[-1].rss_mb["serve_api"],
                    samples[-1].rss_mb["memurai"],
                )
                next_sample += soak.sample_seconds
            if now >= deadline:
                break
            time.sleep(demo.POLL_S)

        elapsed = time.monotonic() - started
        if not reasons:
            if not demo.child_running(pipeline):
                reasons.append("analyze_video.py stopped before the soak duration")
            if not api_ok(base_url):
                reasons.append(
                    "API did not answer /, /cameras and /counts at the end of the soak"
                )
            events_after = sqlite_event_count(db_path)
            if events_after <= events_before:
                reasons.append(
                    f"SQLite event count did not rise ({events_before} -> {events_after})"
                )
            try:
                summaries = summarise_rss(samples, soak, elapsed)
                reasons.extend(rss_growth_reasons(summaries))
            except ValueError as exc:
                summaries = ()
                reasons.append(str(exc))
        else:
            summaries = ()
            events_after = sqlite_event_count(db_path)

        write_samples(samples_path, samples)
        passed = not reasons
        write_report(
            report_path,
            duration_s=elapsed,
            frames_note="looping analyze_video.py --soak",
            events_before=events_before,
            events_after=events_after,
            summaries=summaries,
            reasons=reasons,
            passed=passed,
        )
        logger.info("Wrote %s and %s", report_path, samples_path)
        if passed:
            logger.info("Soak PASS")
            return 0
        for reason in reasons:
            logger.error("Soak FAIL: %s", reason)
        return 1
    except KeyboardInterrupt:
        logger.info("Stopping the soak.")
        return 0
    finally:
        demo.stop_children(children)
        if demo.port_in_use(host, port):
            logger.error("Port %d is still in use after stop", port)


def raise_keyboard_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGINT, raise_keyboard_interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, raise_keyboard_interrupt)
    args = parse_args()
    config_path = demo.resolve_config_path(args.config)
    config = load_config(config_path)
    soak = soak_settings(config, args)
    raise SystemExit(run_soak(config_path, config, soak))


if __name__ == "__main__":
    main()
