"""Unit tests for cross-stream batching. No model or GPU."""

from __future__ import annotations

import pytest

from traffic.detection.batching import (
    collect_cross_stream_batch,
    prepare_inference_batch,
    should_run_batch,
    split_batch_detections,
)
from traffic.detection.cuda import CUDA_MISSING, cuda_available, require_cuda
from traffic.detection.detector import Detection


def _box(name: str) -> Detection:
    return Detection(
        xyxy=(1.0, 2.0, 3.0, 4.0), confidence=0.9, class_id=0, class_name=name
    )


def test_collect_takes_one_frame_per_stream_up_to_max_batch() -> None:
    frames = {"cam_1": "a", "cam_2": "b", "cam_3": "c"}
    batch = collect_cross_stream_batch(frames, ("cam_1", "cam_2", "cam_3"), 2)
    assert [item.stream_id for item in batch] == ["cam_1", "cam_2"]
    assert [item.image for item in batch] == ["a", "b"]


def test_collect_skips_streams_with_no_waiting_frame() -> None:
    frames = {"cam_2": "b"}
    batch = collect_cross_stream_batch(frames, ("cam_1", "cam_2", "cam_3"), 8)
    assert [item.stream_id for item in batch] == ["cam_2"]


def test_split_batch_keeps_stream_order() -> None:
    split = split_batch_detections(
        ("cam_1", "cam_2"),
        ([_box("car")], [_box("bus"), _box("truck")]),
    )
    assert split[0][0] == "cam_1"
    assert [det.class_name for det in split[0][1]] == ["car"]
    assert [det.class_name for det in split[1][1]] == ["bus", "truck"]


def test_split_batch_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        split_batch_detections(("cam_1",), ([], []))


def test_prepare_run_keeps_a_partial_batch() -> None:
    images, real_count = prepare_inference_batch(["a", "b"], 8, "run")
    assert images == ["a", "b"]
    assert real_count == 2


def test_prepare_pad_fills_to_max_batch() -> None:
    images, real_count = prepare_inference_batch(["a", "b"], 4, "pad")
    assert images == ["a", "b", "b", "b"]
    assert real_count == 2


def test_hold_waits_until_full_or_timeout() -> None:
    assert should_run_batch(3, 8, "hold", timed_out=False) is False
    assert should_run_batch(3, 8, "hold", timed_out=True) is True
    assert should_run_batch(8, 8, "hold", timed_out=False) is True
    assert should_run_batch(0, 8, "run", timed_out=True) is False
    assert should_run_batch(3, 8, "run", timed_out=False) is True


def test_require_cuda_explains_the_free_colab_rule() -> None:
    if cuda_available():
        assert require_cuda()
        return
    with pytest.raises(RuntimeError, match="spending cap is \\$0"):
        require_cuda()
    assert "Colab" in CUDA_MISSING
