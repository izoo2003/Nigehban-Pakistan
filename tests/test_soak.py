"""Soak RSS comparison on synthetic samples. No process, model, or video."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.config import SoakConfig
from traffic.pipeline.soak import (
    RssSample,
    allowed_rss_rise_mb,
    rss_growth_reasons,
    summarise_rss,
)


def _soak(**overrides: object) -> SoakConfig:
    values: dict[str, object] = {
        "duration_seconds": 40.0,
        "sample_seconds": 5.0,
        "warmup_seconds": 10.0,
        "compare_window_seconds": 10.0,
        "max_rss_rise_mb": 80.0,
        "max_rss_rise_percent": 10.0,
        "report_path": Path("outputs/phase4/soak_report.md"),
        "samples_path": Path("outputs/phase4/soak_samples.jsonl"),
    }
    values.update(overrides)
    return SoakConfig(**values)  # type: ignore[arg-type]


def _samples(rss_by_elapsed: dict[float, float]) -> list[RssSample]:
    return [
        RssSample(
            elapsed_s=elapsed,
            rss_mb={
                "analyze_video": rss,
                "store_events": 40.0,
                "serve_api": 50.0,
                "memurai": 20.0,
            },
        )
        for elapsed, rss in rss_by_elapsed.items()
    ]


def test_stable_rss_does_not_count_as_growth() -> None:
    samples = _samples({elapsed: 400.0 for elapsed in range(0, 41, 5)})
    summaries = summarise_rss(samples, _soak(), duration_s=40.0)
    pipeline = next(item for item in summaries if item.name == "analyze_video")
    assert pipeline.early_median_mb == pytest.approx(400.0)
    assert pipeline.late_median_mb == pytest.approx(400.0)
    assert pipeline.grew is False
    assert rss_growth_reasons(summaries) == ()


def test_rss_rise_above_the_allowed_floor_fails() -> None:
    rss = {elapsed: 400.0 for elapsed in range(0, 41, 5)}
    for elapsed in range(30, 41, 5):
        rss[float(elapsed)] = 500.0
    summaries = summarise_rss(_samples(rss), _soak(), duration_s=40.0)
    pipeline = next(item for item in summaries if item.name == "analyze_video")
    assert pipeline.rise_mb == pytest.approx(100.0)
    assert pipeline.grew is True
    reasons = rss_growth_reasons(summaries)
    assert len(reasons) == 1
    assert reasons[0].startswith("analyze_video RSS rose")


def test_percent_allowance_can_exceed_the_megabyte_floor() -> None:
    soak = _soak(max_rss_rise_mb=10.0, max_rss_rise_percent=10.0)
    assert allowed_rss_rise_mb(400.0, soak) == pytest.approx(40.0)
    rss = {elapsed: 400.0 for elapsed in range(0, 41, 5)}
    for elapsed in range(30, 41, 5):
        rss[float(elapsed)] = 430.0
    summaries = summarise_rss(_samples(rss), soak, duration_s=40.0)
    pipeline = next(item for item in summaries if item.name == "analyze_video")
    assert pipeline.rise_mb == pytest.approx(30.0)
    assert pipeline.grew is False


def test_missing_window_samples_are_rejected() -> None:
    samples = _samples({0.0: 100.0, 5.0: 100.0})
    with pytest.raises(ValueError, match="not enough RSS samples"):
        summarise_rss(samples, _soak(), duration_s=40.0)
