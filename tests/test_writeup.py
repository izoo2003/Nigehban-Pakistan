"""Phase 5 write-up parsers and capacity math, using the measured reports."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.pipeline.writeup import (
    bar_chart_svg,
    healthy_feed_count,
    kept_load_test_rows,
    parse_load_test_rows,
    parse_profile_stages,
    parse_tensorrt_throughput,
    t4s_for_feeds,
)

ROOT = Path(__file__).resolve().parents[1]


def test_profile_report_lists_inference_as_the_slowest_stage() -> None:
    text = (ROOT / "outputs" / "phase5" / "profile_report.md").read_text(encoding="utf-8")
    stages = parse_profile_stages(text)
    names = [stage.name for stage in stages]
    assert "inference" in names
    inference = next(stage for stage in stages if stage.name == "inference")
    assert inference.mean_ms == 148.84
    assert inference.mean_ms == max(stage.mean_ms for stage in stages)


def test_tensorrt_report_keeps_batch_8_throughput() -> None:
    text = (
        ROOT / "outputs" / "phase5" / "phase5_tensorrt" / "tensorrt_report.md"
    ).read_text(encoding="utf-8")
    rows = parse_tensorrt_throughput(text)
    labels = [row.label for row in rows]
    assert "TensorRT b8" in labels
    batch8 = next(row for row in rows if row.label == "TensorRT b8")
    assert batch8.images_per_s == 294.4


def test_load_test_capacity_is_ten_feeds_and_ten_t4s() -> None:
    text = (ROOT / "outputs" / "phase5" / "load_test_report.md").read_text(
        encoding="utf-8"
    )
    rows = parse_load_test_rows(text)
    kept = kept_load_test_rows(rows)
    assert [row.feeds for row in kept] == [10, 25, 50, 100]
    assert kept[0].fps == 125.87
    assert kept[0].drop_ratio == 0.160
    healthy = healthy_feed_count(rows, 0.5)
    assert healthy == 10
    assert t4s_for_feeds(100, healthy) == 10


def test_t4s_for_feeds_rounds_up() -> None:
    assert t4s_for_feeds(100, 10) == 10
    assert t4s_for_feeds(11, 10) == 2


def test_bar_chart_svg_contains_the_measured_value() -> None:
    svg = bar_chart_svg("Demo", ("10f",), (125.87,), "FPS")
    assert "<svg" in svg
    assert "125.87" in svg
    assert "10f" in svg


def test_bar_chart_svg_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        bar_chart_svg("Demo", ("a",), (1.0, 2.0), "x")
