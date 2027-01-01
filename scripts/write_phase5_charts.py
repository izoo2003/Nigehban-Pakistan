"""Write Phase 5 benchmark charts from the measured reports."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import load_config
from traffic.pipeline.writeup import (
    bar_chart_svg,
    healthy_feed_count,
    kept_load_test_rows,
    parse_load_test_rows,
    parse_profile_stages,
    parse_tensorrt_throughput,
    t4s_for_feeds,
    write_svg,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else Path.cwd() / args.config
    config = load_config(config_path)
    privacy = config.privacy
    stages = parse_profile_stages(privacy.profile_report.read_text(encoding="utf-8"))
    tensorrt = parse_tensorrt_throughput(
        privacy.tensorrt_report.read_text(encoding="utf-8")
    )
    load_rows = parse_load_test_rows(privacy.load_test_report.read_text(encoding="utf-8"))
    kept = kept_load_test_rows(load_rows)
    healthy = healthy_feed_count(load_rows, privacy.healthy_drop_ratio)
    gpu_count = t4s_for_feeds(privacy.feeds_for_cost, healthy)

    charts = privacy.charts_dir
    write_svg(
        charts / "profile_stage_ms.svg",
        bar_chart_svg(
            "Phase 5.1 mean stage time",
            tuple(stage.name for stage in stages),
            tuple(stage.mean_ms for stage in stages),
            "Mean ms",
        ),
    )
    write_svg(
        charts / "tensorrt_images_per_s.svg",
        bar_chart_svg(
            "Phase 5.2 TensorRT throughput",
            tuple(row.label for row in tensorrt),
            tuple(row.images_per_s for row in tensorrt),
            "Images/s",
        ),
    )
    write_svg(
        charts / "load_test_fps.svg",
        bar_chart_svg(
            "Phase 5.4 processed FPS",
            tuple(f"{row.feeds}f/{row.workers}w" for row in kept),
            tuple(row.fps for row in kept),
            "FPS",
        ),
    )
    write_svg(
        charts / "load_test_p95_lag.svg",
        bar_chart_svg(
            "Phase 5.4 p95 lag",
            tuple(f"{row.feeds}f/{row.workers}w" for row in kept),
            tuple(row.p95_lag_s for row in kept),
            "Seconds",
        ),
    )
    write_svg(
        charts / "load_test_drop_ratio.svg",
        bar_chart_svg(
            "Phase 5.4 drop ratio",
            tuple(f"{row.feeds}f/{row.workers}w" for row in kept),
            tuple(row.drop_ratio for row in kept),
            "Drop ratio",
        ),
    )
    gpu_values = tuple(0.0 if row.gpu_mean is None else row.gpu_mean for row in kept)
    write_svg(
        charts / "load_test_gpu_mean.svg",
        bar_chart_svg(
            "Phase 5.4 GPU mean",
            tuple(f"{row.feeds}f/{row.workers}w" for row in kept),
            gpu_values,
            "GPU %",
        ),
    )
    summary = charts / "capacity.md"
    summary.write_text(
        "\n".join(
            [
                "# Phase 5.5 capacity",
                "",
                f"- Healthy feed count: {healthy}",
                f"- Feeds for cost: {privacy.feeds_for_cost}",
                f"- T4 GPUs needed: {gpu_count}",
                "- Measured Colab spend: $0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    logger.info("Wrote charts to %s", charts)
    logger.info(
        "Healthy feeds %d; %d feeds need %d T4 GPU(s); measured spend $0",
        healthy,
        privacy.feeds_for_cost,
        gpu_count,
    )


if __name__ == "__main__":
    main()
