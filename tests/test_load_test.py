"""Load-test helpers that do not load a model, GPU, or video."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.config import LoadTestConfig
from traffic.ingest.frame_queue import FrameQueue
from traffic.ingest.video_reader import Frame
from traffic.pipeline.load_test import (
    LoadLevelResult,
    assign_feeds,
    drop_ratio,
    fanout_frame,
    parse_gpu_percent,
    should_add_worker,
    write_report,
)
from traffic.pipeline.stats import percentile


def _config(**overrides: object) -> LoadTestConfig:
    values: dict[str, object] = {
        "spend_cap_usd": 0.0,
        "host": "colab_free",
        "feed_counts": (10, 25, 50, 100),
        "queue_size": 2,
        "run_seconds": 30.0,
        "sample_seconds": 1.0,
        "camera_prefix": "cam",
        "max_batch": 8,
        "partial_batch": "pad",
        "weights": Path("models/yolo26n_local.pt"),
        "engine": Path("models/yolo26n_local_fp16.engine"),
        "imgsz": 640,
        "start_workers": 1,
        "max_workers": 2,
        "gpu_idle_percent": 70.0,
        "max_p95_lag_s": 2.0,
        "max_drop_ratio": 0.5,
        "min_fps_ratio": 0.5,
        "output_dir": Path("outputs/phase5/load_test"),
        "report_path": Path("outputs/phase5/load_test_report.md"),
        "pack_dir": Path("outputs/phase5/load_test_pack"),
    }
    values.update(overrides)
    return LoadTestConfig(**values)  # type: ignore[arg-type]


def _result(**overrides: object) -> LoadLevelResult:
    values: dict[str, object] = {
        "feed_count": 10,
        "workers": 1,
        "elapsed_s": 30.0,
        "processed": 4500,
        "fps": 150.0,
        "paced_fps": 15.0,
        "p95_lag_s": 0.2,
        "mean_lag_s": 0.1,
        "max_lag_s": 0.4,
        "drops": 10,
        "drop_ratio": 0.002,
        "gpu_percent_mean": 80.0,
        "gpu_percent_p95": 90.0,
        "events": 40,
    }
    values.update(overrides)
    return LoadLevelResult(**values)  # type: ignore[arg-type]


def test_fanout_frame_gives_each_queue_its_own_copy() -> None:
    import numpy as np

    queues = [FrameQueue(2), FrameQueue(2)]
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[0, 0] = (1, 2, 3)
    fanout_frame(queues, Frame(7, 1.5, image), enqueued_at=10.0)
    first = queues[0].get(0)
    second = queues[1].get(0)
    assert first is not None and second is not None
    assert first.frame.index == 7
    assert second.enqueued_at == 10.0
    first.frame.image[0, 0] = (9, 9, 9)
    assert tuple(second.frame.image[0, 0]) == (1, 2, 3)
    assert tuple(image[0, 0]) == (1, 2, 3)


def test_assign_feeds_round_robins_across_workers() -> None:
    ids = ("cam_1", "cam_2", "cam_3", "cam_4", "cam_5")
    assert assign_feeds(ids, 2) == (("cam_1", "cam_3", "cam_5"), ("cam_2", "cam_4"))


def test_assign_feeds_rejects_zero_workers() -> None:
    with pytest.raises(ValueError, match="worker_count"):
        assign_feeds(("cam_1",), 0)


def test_parse_gpu_percent_reads_nvidia_smi_output() -> None:
    assert parse_gpu_percent("45\n") == 45.0
    assert parse_gpu_percent(" 72 % ") == 72.0


def test_parse_gpu_percent_rejects_empty_or_out_of_range() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_gpu_percent("  ")
    with pytest.raises(ValueError, match="0 to 100"):
        parse_gpu_percent("140")


def test_p95_lag_uses_the_shared_percentile() -> None:
    lags = [0.1, 0.2, 0.3, 0.4, 1.0]
    assert percentile(lags, 0.95) == pytest.approx(0.88)


def test_drop_ratio_counts_kept_and_dropped_frames() -> None:
    assert drop_ratio(80, 20) == 0.2
    assert drop_ratio(0, 0) == 0.0


def test_should_add_worker_when_behind_and_gpu_is_idle() -> None:
    result = _result(p95_lag_s=2.5, gpu_percent_mean=40.0, fps=40.0, drop_ratio=0.6)
    assert should_add_worker(result, _config(), workers=1) is True


def test_should_not_add_worker_when_gpu_is_already_busy() -> None:
    result = _result(p95_lag_s=2.5, gpu_percent_mean=92.0, fps=40.0, drop_ratio=0.6)
    assert should_add_worker(result, _config(), workers=1) is False


def test_should_not_add_worker_at_the_worker_cap() -> None:
    result = _result(p95_lag_s=2.5, gpu_percent_mean=40.0)
    assert should_add_worker(result, _config(), workers=2) is False


def test_write_report_records_the_check_columns(tmp_path: Path) -> None:
    path = tmp_path / "load_test_report.md"
    write_report(path, "Tesla T4", [_result()])
    text = path.read_text(encoding="utf-8")
    assert "Tesla T4" in text
    assert "p95 lag s" in text
    assert "Drops" in text
    assert "GPU mean %" in text
    assert (
        "| 10 | 1 | 4500 | 150.00 | 0.200 | 10 | 0.002 | 80.0 | 90.0 | 40 | no |"
        in text
    )
