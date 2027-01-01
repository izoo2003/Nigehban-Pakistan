"""Unit tests for pipeline stage timing. No model or video."""

from __future__ import annotations

import pytest

from traffic.pipeline.profile import (
    REQUIRED_STAGES,
    StageClock,
    StageStats,
    bottleneck_stage,
    percentile,
)


def test_percentile_interpolates_between_neighbours() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 1.0) == 40.0
    assert percentile(values, 0.5) == 25.0


def test_percentile_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        percentile([], 0.5)


def test_stage_clock_summarises_mean_and_share() -> None:
    clock = StageClock(("decode", "inference"))
    clock.add("decode", 10.0)
    clock.add("decode", 30.0)
    clock.add("inference", 40.0)
    clock.add("inference", 80.0)
    stats = {stage.name: stage for stage in clock.summarise()}
    assert stats["decode"].mean_ms == 20.0
    assert stats["inference"].mean_ms == 60.0
    assert stats["decode"].share == pytest.approx(0.25)
    assert stats["inference"].share == pytest.approx(0.75)
    assert stats["inference"].p50_ms == 60.0


def test_stage_clock_rejects_unknown_stage() -> None:
    clock = StageClock(("decode",))
    with pytest.raises(KeyError, match="Unknown profile stage"):
        clock.add("inference", 1.0)


def test_stage_clock_needs_samples() -> None:
    clock = StageClock(("decode", "inference"))
    clock.add("decode", 1.0)
    with pytest.raises(ValueError, match="no samples"):
        clock.summarise()


def test_bottleneck_picks_the_slowest_required_stage() -> None:
    stages = (
        StageStats("decode", 2, 5.0, 5.0, 5.0, 0.05),
        StageStats("inference", 2, 80.0, 80.0, 90.0, 0.80),
        StageStats("tracking", 2, 3.0, 3.0, 3.0, 0.03),
        StageStats("events", 2, 4.0, 4.0, 4.0, 0.04),
        StageStats("storage", 2, 2.0, 2.0, 2.0, 0.02),
        StageStats("draw", 2, 6.0, 6.0, 6.0, 0.06),
    )
    assert bottleneck_stage(stages, REQUIRED_STAGES) == "inference"
    assert bottleneck_stage(stages) == "inference"


def test_bottleneck_can_name_an_extra_stage() -> None:
    stages = (
        StageStats("decode", 1, 5.0, 5.0, 5.0, 0.1),
        StageStats("inference", 1, 20.0, 20.0, 20.0, 0.3),
        StageStats("video_write", 1, 40.0, 40.0, 40.0, 0.6),
    )
    assert bottleneck_stage(stages, REQUIRED_STAGES) == "inference"
    assert bottleneck_stage(stages) == "video_write"
