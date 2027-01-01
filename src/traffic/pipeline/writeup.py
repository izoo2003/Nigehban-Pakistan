"""Parse measured Phase 5 reports and draw SVG charts."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

_TABLE_ROW = re.compile(r"^\|(.+)\|$")


@dataclass(frozen=True)
class ProfileStage:
    name: str
    mean_ms: float


@dataclass(frozen=True)
class TensorrtThroughput:
    label: str
    images_per_s: float


@dataclass(frozen=True)
class LoadTestRow:
    feeds: int
    workers: int
    fps: float
    p95_lag_s: float
    drop_ratio: float
    gpu_mean: float | None
    retried: bool


def _cells(line: str) -> list[str] | None:
    match = _TABLE_ROW.match(line.strip())
    if match is None:
        return None
    return [cell.strip() for cell in match.group(1).split("|")]


def parse_profile_stages(text: str) -> tuple[ProfileStage, ...]:
    """Read mean milliseconds per stage from the 5.1 profile report."""
    stages: list[ProfileStage] = []
    for line in text.splitlines():
        cells = _cells(line)
        if cells is None or len(cells) < 3:
            continue
        if cells[0] in {"Stage", "---"} or set(cells[0]) <= {"-", ":"}:
            continue
        try:
            mean_ms = float(cells[2])
        except ValueError:
            continue
        stages.append(ProfileStage(cells[0], mean_ms))
    if not stages:
        raise ValueError("profile report has no stage rows")
    return tuple(stages)


def parse_tensorrt_throughput(text: str) -> tuple[TensorrtThroughput, ...]:
    """Read images/s rows from the 5.2 TensorRT report."""
    rows: list[TensorrtThroughput] = []
    for line in text.splitlines():
        cells = _cells(line)
        if cells is None or len(cells) < 8:
            continue
        if cells[0] in {"Model", "---"} or set(cells[0]) <= {"-", ":"}:
            continue
        try:
            batch = int(cells[1])
            images_per_s = float(cells[7])
        except ValueError:
            continue
        name = "TensorRT" if cells[0].endswith(".engine") else "PyTorch"
        rows.append(TensorrtThroughput(f"{name} b{batch}", images_per_s))
    if not rows:
        raise ValueError("TensorRT report has no throughput rows")
    return tuple(rows)


def parse_load_test_rows(text: str) -> tuple[LoadTestRow, ...]:
    """Read every measured 5.4 load-test row."""
    rows: list[LoadTestRow] = []
    for line in text.splitlines():
        cells = _cells(line)
        if cells is None or len(cells) < 11:
            continue
        if cells[0] in {"Feeds", "---"} or set(cells[0]) <= {"-", ":"}:
            continue
        try:
            gpu_mean = None if cells[7] == "n/a" else float(cells[7])
            rows.append(
                LoadTestRow(
                    feeds=int(cells[0]),
                    workers=int(cells[1]),
                    fps=float(cells[3]),
                    p95_lag_s=float(cells[4]),
                    drop_ratio=float(cells[6]),
                    gpu_mean=gpu_mean,
                    retried=cells[10] == "yes",
                )
            )
        except ValueError:
            continue
    if not rows:
        raise ValueError("load-test report has no result rows")
    return tuple(rows)


def kept_load_test_rows(rows: tuple[LoadTestRow, ...]) -> tuple[LoadTestRow, ...]:
    """Keep the final worker count for each feed level."""
    kept: dict[int, LoadTestRow] = {}
    for row in rows:
        kept[row.feeds] = row
    return tuple(kept[feeds] for feeds in sorted(kept))


def healthy_feed_count(
    rows: tuple[LoadTestRow, ...], max_drop_ratio: float
) -> int:
    """Return the largest feed count whose kept drop ratio stays under the limit."""
    healthy = [
        row.feeds
        for row in kept_load_test_rows(rows)
        if row.drop_ratio < max_drop_ratio
    ]
    if not healthy:
        raise ValueError("no load-test level stayed under the drop-ratio limit")
    return max(healthy)


def t4s_for_feeds(feed_count: int, healthy_feeds: int) -> int:
    """How many GPUs of the measured healthy size are needed for `feed_count`."""
    if feed_count < 1:
        raise ValueError(f"feed_count must be >= 1, got {feed_count}")
    if healthy_feeds < 1:
        raise ValueError(f"healthy_feeds must be >= 1, got {healthy_feeds}")
    return math.ceil(feed_count / healthy_feeds)


def bar_chart_svg(
    title: str,
    labels: tuple[str, ...],
    values: tuple[float, ...],
    ylabel: str,
) -> str:
    """Draw a simple bar chart as SVG text."""
    if not labels or len(labels) != len(values):
        raise ValueError("labels and values must be non-empty and the same length")
    width = 720
    height = 360
    left = 70
    bottom = 70
    top = 40
    right = 20
    plot_w = width - left - right
    plot_h = height - top - bottom
    peak = max(values) if max(values) > 0 else 1.0
    bar_w = plot_w / len(values)
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" '
            f'font-family="sans-serif" font-size="16">{_escape(title)}</text>'
        ),
        (
            f'<text x="16" y="{height / 2:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" '
            f'transform="rotate(-90 16 {height / 2:.1f})">{_escape(ylabel)}</text>'
        ),
        (
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
            'stroke="#333" />'
        ),
        (
            f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
            f'y2="{top + plot_h}" stroke="#333" />'
        ),
    ]
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        bar_h = 0.0 if peak == 0 else (value / peak) * plot_h
        x = left + index * bar_w + bar_w * 0.15
        y = top + plot_h - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.7:.1f}" '
            f'height="{bar_h:.1f}" fill="#2b6cb0"/>'
        )
        parts.append(
            f'<text x="{x + bar_w * 0.35:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11">{value:g}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w * 0.35:.1f}" y="{top + plot_h + 18:.1f}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="11">'
            f"{_escape(label)}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_svg(path: Path, svg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
