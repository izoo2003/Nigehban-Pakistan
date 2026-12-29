"""Multi-feed helpers that do not load a model or open a video."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.config import FeedsConfig
from traffic.pipeline.multi_feed import FeedRunResult, camera_ids, saturation_reasons


def _feeds(**overrides: object) -> FeedsConfig:
    values: dict[str, object] = {
        "start_count": 2,
        "max_count": 8,
        "queue_size": 2,
        "run_seconds": 30.0,
        "sample_seconds": 1.0,
        "camera_prefix": "cam",
        "max_cpu_percent": 90.0,
        "max_ram_mb": 6000.0,
        "max_lag_s": 2.0,
        "min_fps_ratio": 0.5,
        "output_dir": Path("outputs/phase4/feeds"),
        "report_path": Path("outputs/phase4/feeds_report.md"),
    }
    values.update(overrides)
    return FeedsConfig(**values)  # type: ignore[arg-type]


def _result(**overrides: object) -> FeedRunResult:
    values: dict[str, object] = {
        "feed_count": 2,
        "elapsed_s": 30.0,
        "processed": 600,
        "fps": 20.0,
        "paced_fps": 15.0,
        "mean_lag_s": 0.1,
        "max_lag_s": 0.2,
        "drops": 0,
        "cpu_percent": 40.0,
        "process_cpu_percent": 80.0,
        "ram_mb": 1500.0,
        "camera_ids": ("cam_1", "cam_2"),
        "events": 10,
    }
    values.update(overrides)
    return FeedRunResult(**values)  # type: ignore[arg-type]


def test_camera_ids_are_unique_and_prefixed() -> None:
    assert camera_ids("cam", 3) == ("cam_1", "cam_2", "cam_3")


def test_camera_ids_reject_zero_feeds() -> None:
    with pytest.raises(ValueError, match="feed count"):
        camera_ids("cam", 0)


def test_healthy_run_is_not_saturated() -> None:
    assert saturation_reasons(_result(), _feeds()) == ()


def test_high_lag_marks_the_run_saturated() -> None:
    reasons = saturation_reasons(_result(mean_lag_s=2.5), _feeds())
    assert any("lag" in reason for reason in reasons)


def test_low_fps_ratio_marks_the_run_saturated() -> None:
    reasons = saturation_reasons(_result(fps=10.0, feed_count=2, paced_fps=15.0), _feeds())
    assert any("FPS ratio" in reason for reason in reasons)
