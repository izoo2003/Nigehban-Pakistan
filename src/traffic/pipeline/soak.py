"""RSS sampling helpers for the Phase 4 demo soak."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from traffic.config import SoakConfig

PROCESS_NAMES = ("analyze_video", "store_events", "serve_api", "memurai")


@dataclass(frozen=True)
class RssSample:
    """One RSS snapshot of the demo processes, in megabytes."""

    elapsed_s: float
    rss_mb: Mapping[str, float]


@dataclass(frozen=True)
class ProcessRssSummary:
    """Early and late RSS medians for one process."""

    name: str
    early_median_mb: float
    late_median_mb: float
    peak_mb: float
    rise_mb: float
    allowed_rise_mb: float
    grew: bool


def allowed_rss_rise_mb(early_median_mb: float, soak: SoakConfig) -> float:
    """Allow the larger of the megabyte floor and the percent of early RSS."""
    percent_rise = early_median_mb * soak.max_rss_rise_percent / 100.0
    return max(soak.max_rss_rise_mb, percent_rise)


def window_values(
    samples: Sequence[RssSample],
    name: str,
    start_s: float,
    end_s: float,
) -> list[float]:
    return [
        float(sample.rss_mb[name])
        for sample in samples
        if start_s <= sample.elapsed_s < end_s and name in sample.rss_mb
    ]


def summarise_rss(
    samples: Sequence[RssSample],
    soak: SoakConfig,
    duration_s: float,
    names: Sequence[str] = PROCESS_NAMES,
) -> tuple[ProcessRssSummary, ...]:
    """Compare post-warmup RSS with the last compare window."""
    if not samples:
        raise ValueError("soak produced no RSS samples")
    early_start = soak.warmup_seconds
    early_end = soak.warmup_seconds + soak.compare_window_seconds
    late_end = max(duration_s, samples[-1].elapsed_s) + 1e-6
    late_start = late_end - soak.compare_window_seconds
    summaries: list[ProcessRssSummary] = []
    for name in names:
        early = window_values(samples, name, early_start, early_end)
        late = window_values(samples, name, late_start, late_end)
        if not early or not late:
            raise ValueError(f"not enough RSS samples for {name}")
        early_median = float(median(early))
        late_median = float(median(late))
        peak = max(float(sample.rss_mb[name]) for sample in samples if name in sample.rss_mb)
        rise = late_median - early_median
        allowed = allowed_rss_rise_mb(early_median, soak)
        summaries.append(
            ProcessRssSummary(
                name=name,
                early_median_mb=early_median,
                late_median_mb=late_median,
                peak_mb=peak,
                rise_mb=rise,
                allowed_rise_mb=allowed,
                grew=rise > allowed,
            )
        )
    return tuple(summaries)


def rss_growth_reasons(summaries: Iterable[ProcessRssSummary]) -> tuple[str, ...]:
    return tuple(
        (
            f"{item.name} RSS rose {item.rise_mb:.1f} MB "
            f"({item.early_median_mb:.1f} -> {item.late_median_mb:.1f}), "
            f"allowed {item.allowed_rise_mb:.1f} MB"
        )
        for item in summaries
        if item.grew
    )


def write_samples(path: Path, samples: Sequence[RssSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(
                json.dumps(
                    {"elapsed_s": sample.elapsed_s, "rss_mb": dict(sample.rss_mb)},
                    sort_keys=True,
                )
                + "\n"
            )


def write_report(
    path: Path,
    *,
    duration_s: float,
    frames_note: str,
    events_before: int,
    events_after: int,
    summaries: Sequence[ProcessRssSummary],
    reasons: Sequence[str],
    passed: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 4 soak report",
        "",
        f"- Duration: {duration_s:.1f} s",
        f"- Events in SQLite: {events_before} -> {events_after}",
        f"- Pipeline: {frames_note}",
        f"- Result: {'PASS' if passed else 'FAIL'}",
        "",
        "| Process | Early median MB | Late median MB | Peak MB | Rise MB | Allowed MB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summaries:
        lines.append(
            f"| {item.name} | {item.early_median_mb:.1f} | {item.late_median_mb:.1f} | "
            f"{item.peak_mb:.1f} | {item.rise_mb:.1f} | {item.allowed_rise_mb:.1f} |"
        )
    if reasons:
        lines.extend(["", "Reasons:"])
        lines.extend(f"- {reason}" for reason in reasons)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
