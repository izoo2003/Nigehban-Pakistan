"""Tests for loading the pipeline YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from traffic.config import ConfigError, load_config


def _base() -> dict[str, Any]:
    return {
        "video": {
            "camera_id": "cam-1",
            "path": "data/clip.mp4",
            "stride": 2,
            "resize_width": 960,
            "max_frames": None,
        },
        "detection": {
            "weights": "models/yolo26n.pt",
            "classes": ["car", "motorcycle", "bus", "truck"],
            "confidence": 0.25,
            "imgsz": 640,
            "device": "cpu",
        },
        "tracking": {
            "activation_confidence": 0.5,
            "high_confidence": 0.4,
            "match_iou": 0.1,
            "min_consecutive_frames": 2,
            "lost_track_seconds": 1.0,
            "short_track_seconds": 1.0,
        },
        "debug": {
            "detections_dir": "outputs/detections",
            "sample_frames": 10,
            "tracking_video": "outputs/tracking/tracked.mp4",
            "tracking_max_seconds": 120,
        },
        "counting": {
            "line": {"start": [0.55, 0.38], "end": [0.45, 0.88]},
            "directions": {"positive": "leftward", "negative": "rightward"},
            "recount_cooldown_seconds": 1.0,
            "max_seconds": 60,
            "output_video": "outputs/counting/counted.mp4",
        },
        "calibration": {
            "image_points": [[0.33, 0.41], [0.65, 0.43], [0.80, 0.83], [0.20, 0.79]],
            "world_points_m": [[0.0, 0.0], [6.0, 0.0], [6.0, 7.0], [0.0, 7.0]],
            "reference_check": {
                "start": [0.576, 0.385],
                "end": [0.662, 0.388],
                "expected_meters": 1.88,
            },
            "debug_image": "outputs/calibration/calibration_check.jpg",
        },
        "speed": {
            "window_seconds": 0.8,
            "min_samples": 3,
            "min_displacement_m": 0.5,
            "max_plausible_kmh": 140.0,
            "smoothing_alpha": 0.35,
            "speed_limit_kmh": 60.0,
        },
        "wrong_way": {
            "lanes": [
                {
                    "name": "far_lane",
                    "polygon": [[0.04, 0.405], [0.88, 0.435], [0.88, 0.565], [0.04, 0.515]],
                    "allowed_direction": [-1.0, 0.0],
                },
                {
                    "name": "near_lane",
                    "polygon": [[0.04, 0.525], [0.88, 0.580], [0.88, 0.880], [0.04, 0.800]],
                    "allowed_direction": [1.0, 0.0],
                },
            ],
            "min_consecutive_frames": 5,
            "min_step_m": 0.15,
            "min_total_distance_m": 1.5,
            "opposing_cos_threshold": -0.5,
        },
        "events": {
            "jsonl_path": "outputs/phase2/events.jsonl",
            "evidence_dir": "outputs/phase2/evidence",
            "save_evidence": True,
            "output_video": "outputs/phase2/analyzed.mp4",
            "topdown_image": "outputs/phase2/topdown_tracks.png",
            "max_seconds": 60,
        },
        "event_bus": {
            "backend": "redis",
            "redis_url": "redis://localhost:6379/0",
            "stream": "traffic:events",
            "max_length": 10000,
            "publish_retry_seconds": 5,
        },
        "event_storage": {
            "db_path": "data/events.db",
            "group": "storage",
            "consumer": "storage-1",
            "batch_size": 100,
            "block_ms": 1000,
            "retry_seconds": 5,
        },
        "api": {
            "host": "127.0.0.1",
            "port": 8000,
            "default_limit": 50,
            "max_limit": 200,
            "default_bucket_seconds": 60,
            "dashboard_group": "dashboard",
            "dashboard_consumer": "dashboard-1",
            "live_block_ms": 1000,
            "recent_event_limit": 50,
        },
        "feeds": {
            "start_count": 2,
            "max_count": 8,
            "queue_size": 2,
            "run_seconds": 30,
            "sample_seconds": 1.0,
            "camera_prefix": "cam",
            "max_cpu_percent": 90,
            "max_ram_mb": 6000,
            "max_lag_s": 2.0,
            "min_fps_ratio": 0.5,
            "output_dir": "outputs/phase4/feeds",
            "report_path": "outputs/phase4/feeds_report.md",
        },
        "soak": {
            "duration_seconds": 3600,
            "sample_seconds": 10,
            "warmup_seconds": 300,
            "compare_window_seconds": 600,
            "max_rss_rise_mb": 80,
            "max_rss_rise_percent": 10,
            "report_path": "outputs/phase4/soak_report.md",
            "samples_path": "outputs/phase4/soak_samples.jsonl",
        },
        "profile": {
            "seconds": 60,
            "warmup_frames": 10,
            "stream": "traffic:profile",
            "group": "profile-storage",
            "consumer": "profile-storage-1",
            "db_path": "outputs/phase5/profile_events.db",
            "jsonl_path": "outputs/phase5/events.jsonl",
            "evidence_dir": "outputs/phase5/evidence",
            "output_video": "outputs/phase5/profiled.mp4",
            "report_path": "outputs/phase5/profile_report.md",
        },
        "tensorrt": {
            "spend_cap_usd": 0,
            "host": "colab_free",
            "weights": "models/yolo26n_local.pt",
            "engine": "models/yolo26n_local_fp16.engine",
            "imgsz": 640,
            "max_batch": 8,
            "batch_sizes": [1, 2, 4, 8],
            "warmup": 10,
            "frames": 200,
            "partial_batch": "run",
            "report_path": "outputs/phase5/tensorrt_report.md",
            "eval_report_json": "outputs/phase5/tensorrt_eval.json",
            "eval_report_md": "outputs/phase5/tensorrt_eval.md",
            "phase3_map50": 0.3423,
            "pack_dir": "outputs/phase5/colab_pack",
        },
        "backends": {
            "spend_cap_usd": 0,
            "host": "colab_free",
            "pack_dir": "outputs/phase5/backends_pack",
            "report_path": "outputs/phase5/backends_report.md",
        },
        "load_test": {
            "spend_cap_usd": 0,
            "host": "colab_free",
            "feed_counts": [10, 25, 50, 100],
            "queue_size": 2,
            "run_seconds": 30,
            "sample_seconds": 1.0,
            "camera_prefix": "cam",
            "max_batch": 8,
            "partial_batch": "pad",
            "weights": "models/yolo26n_local.pt",
            "engine": "models/yolo26n_local_fp16.engine",
            "imgsz": 640,
            "start_workers": 1,
            "max_workers": 2,
            "gpu_idle_percent": 70,
            "max_p95_lag_s": 2.0,
            "max_drop_ratio": 0.5,
            "min_fps_ratio": 0.5,
            "output_dir": "outputs/phase5/load_test",
            "report_path": "outputs/phase5/load_test_report.md",
            "pack_dir": "outputs/phase5/load_test_pack",
        },
        "privacy": {
            "demo_seconds": 120,
            "face_weights": "models/face_detection_yunet_2026may.onnx",
            "plate_weights": "models/license_plate_detector.pt",
            "plate_class": "license_plate",
            "face_confidence": 0.6,
            "face_nms": 0.3,
            "face_top_k": 5000,
            "plate_confidence": 0.10,
            "plate_max_area_fraction": 0.03,
            "imgsz": 640,
            "device": "cpu",
            "box_expand": 1.25,
            "blur_kernel": 31,
            "annotated_video": "outputs/phase5/demo_2min_raw.mp4",
            "jsonl_path": "outputs/phase5/demo_events.jsonl",
            "evidence_dir": "outputs/phase5/demo_evidence",
            "topdown_image": "outputs/phase5/demo_topdown.png",
            "output_video": "outputs/phase5/demo_2min.mp4",
            "report_path": "outputs/phase5/demo_blur_report.md",
            "charts_dir": "outputs/phase5/charts",
            "profile_report": "outputs/phase5/profile_report.md",
            "tensorrt_report": "outputs/phase5/phase5_tensorrt/tensorrt_report.md",
            "load_test_report": "outputs/phase5/load_test_report.md",
            "healthy_drop_ratio": 0.5,
            "feeds_for_cost": 100,
        },
        "benchmark": {
            "models": ["models/yolo26n.pt", "models/yolo26n_openvino_model"],
            "frames": 200,
            "warmup": 10,
            "match_iou": 0.5,
        },
    }


def _write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_valid_config_loads(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, _base()))
    assert config.video.path == Path("data/clip.mp4")
    assert config.video.stride == 2
    assert config.video.resize_width == 960
    assert config.video.max_frames is None
    assert config.video.time_scale == 1.0
    assert config.detection.weights == Path("models/yolo26n.pt")
    assert config.detection.classes == ("car", "motorcycle", "bus", "truck")
    assert config.detection.confidence == 0.25
    assert config.detection.imgsz == 640
    assert config.detection.device == "cpu"
    assert config.detection.drop_edge_blobs.enabled is False
    assert config.debug.detections_dir == Path("outputs/detections")
    assert config.debug.sample_frames == 10
    assert config.benchmark.models == (
        Path("models/yolo26n.pt"),
        Path("models/yolo26n_openvino_model"),
    )
    assert config.benchmark.frames == 200
    assert config.benchmark.warmup == 10
    assert config.benchmark.match_iou == 0.5
    assert config.tracking.activation_confidence == 0.5
    assert config.tracking.high_confidence == 0.4
    assert config.tracking.match_iou == 0.1
    assert config.tracking.min_consecutive_frames == 2
    assert config.tracking.lost_track_seconds == 1.0
    assert config.tracking.short_track_seconds == 1.0
    assert config.debug.tracking_video == Path("outputs/tracking/tracked.mp4")
    assert config.debug.tracking_max_seconds == 120.0
    assert config.counting.line.start == (0.55, 0.38)
    assert config.counting.line.end == (0.45, 0.88)
    assert config.counting.positive_direction == "leftward"
    assert config.counting.negative_direction == "rightward"
    assert config.counting.recount_cooldown_seconds == 1.0
    assert config.counting.max_seconds == 60.0
    assert config.counting.output_video == Path("outputs/counting/counted.mp4")
    assert len(config.calibration.image_points) == 4
    assert config.calibration.world_points_m == (
        (0.0, 0.0),
        (6.0, 0.0),
        (6.0, 7.0),
        (0.0, 7.0),
    )
    assert config.calibration.reference_check is not None
    assert config.calibration.reference_check.expected_meters == 1.88
    assert config.calibration.debug_image == Path("outputs/calibration/calibration_check.jpg")
    assert config.speed.window_seconds == 0.8
    assert config.speed.min_samples == 3
    assert config.speed.min_displacement_m == 0.5
    assert config.speed.max_plausible_kmh == 140.0
    assert config.speed.smoothing_alpha == 0.35
    assert config.speed.speed_limit_kmh == 60.0
    assert [lane.name for lane in config.wrong_way.lanes] == ["far_lane", "near_lane"]
    assert config.wrong_way.lanes[0].allowed_direction == (-1.0, 0.0)
    assert config.wrong_way.min_consecutive_frames == 5
    assert config.wrong_way.min_step_m == 0.15
    assert config.wrong_way.min_total_distance_m == 1.5
    assert config.wrong_way.opposing_cos_threshold == -0.5
    assert config.wrong_way.road_type == "one_way"
    assert config.events.jsonl_path == Path("outputs/phase2/events.jsonl")
    assert config.events.evidence_dir == Path("outputs/phase2/evidence")
    assert config.events.save_evidence is True
    assert config.events.output_video == Path("outputs/phase2/analyzed.mp4")
    assert config.events.topdown_image == Path("outputs/phase2/topdown_tracks.png")
    assert config.events.max_seconds == 60.0


def test_tracking_max_seconds_can_be_null(tmp_path: Path) -> None:
    data = _base()
    data["debug"]["tracking_max_seconds"] = None
    assert load_config(_write(tmp_path, data)).debug.tracking_max_seconds is None


@pytest.mark.parametrize("seconds", [0, -1, "long", True])
def test_invalid_tracking_max_seconds_is_rejected(tmp_path: Path, seconds: Any) -> None:
    data = _base()
    data["debug"]["tracking_max_seconds"] = seconds
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("activation_confidence", 0),
        ("activation_confidence", 1),
        ("high_confidence", 1.2),
        ("match_iou", -0.1),
        ("match_iou", "loose"),
        ("min_consecutive_frames", 0),
        ("lost_track_seconds", 0),
        ("lost_track_seconds", True),
        ("short_track_seconds", -2),
    ],
)
def test_invalid_tracking_values_are_rejected(tmp_path: Path, key: str, value: Any) -> None:
    data = _base()
    data["tracking"][key] = value
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_invalid_drop_edge_blobs_edge_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["detection"]["drop_edge_blobs"] = {
        "enabled": True,
        "edge": "middle",
        "max_gap_fraction": 0.02,
        "min_bottom_fraction": 0.92,
        "min_area_fraction": 0.10,
    }
    with pytest.raises(ConfigError, match="drop_edge_blobs.edge"):
        load_config(_write(tmp_path, data))


def test_high_confidence_below_detection_confidence_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["tracking"]["high_confidence"] = 0.2
    data["tracking"]["activation_confidence"] = 0.2
    with pytest.raises(ConfigError, match="detection.confidence"):
        load_config(_write(tmp_path, data))


def test_activation_below_high_confidence_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["tracking"]["activation_confidence"] = 0.3
    with pytest.raises(ConfigError, match="no effect"):
        load_config(_write(tmp_path, data))


def test_optional_video_values_default(tmp_path: Path) -> None:
    data = _base()
    data["video"] = {"camera_id": "cam-1", "path": "data/clip.mp4"}
    config = load_config(_write(tmp_path, data))
    assert config.video.stride == 1
    assert config.video.resize_width is None
    assert config.video.time_scale == 1.0


@pytest.mark.parametrize("time_scale", [0, -1.3, "fast", True])
def test_invalid_time_scale_is_rejected(tmp_path: Path, time_scale: Any) -> None:
    data = _base()
    data["video"]["time_scale"] = time_scale
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("stride", [0, -1, 1.5, True])
def test_invalid_stride_is_rejected(tmp_path: Path, stride: Any) -> None:
    data = _base()
    data["video"]["stride"] = stride
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_invalid_resize_width_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["video"]["resize_width"] = 0
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("confidence", [0, 1, 1.5, -0.1, "high", True])
def test_invalid_confidence_is_rejected(tmp_path: Path, confidence: Any) -> None:
    data = _base()
    data["detection"]["confidence"] = confidence
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("classes", [[], "car", [""], [1, 2]])
def test_invalid_classes_are_rejected(tmp_path: Path, classes: Any) -> None:
    data = _base()
    data["detection"]["classes"] = classes
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_invalid_imgsz_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["detection"]["imgsz"] = 0
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_invalid_sample_frames_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["debug"]["sample_frames"] = 0
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("frames", [0, -5, 2.5, True])
def test_invalid_benchmark_frames_is_rejected(tmp_path: Path, frames: Any) -> None:
    data = _base()
    data["benchmark"]["frames"] = frames
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("match_iou", [0, -0.1, 1.01, "half", True])
def test_invalid_match_iou_is_rejected(tmp_path: Path, match_iou: Any) -> None:
    data = _base()
    data["benchmark"]["match_iou"] = match_iou
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("models", [[], ["models/yolo26n.pt"], "models/yolo26n.pt", ["a", ""]])
def test_invalid_benchmark_models_are_rejected(tmp_path: Path, models: Any) -> None:
    data = _base()
    data["benchmark"]["models"] = models
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_counting_max_seconds_can_be_null(tmp_path: Path) -> None:
    data = _base()
    data["counting"]["max_seconds"] = None
    assert load_config(_write(tmp_path, data)).counting.max_seconds is None


def test_recount_cooldown_defaults_to_zero_and_accepts_zero(tmp_path: Path) -> None:
    data = _base()
    del data["counting"]["recount_cooldown_seconds"]
    assert load_config(_write(tmp_path, data)).counting.recount_cooldown_seconds == 0.0

    data["counting"]["recount_cooldown_seconds"] = 0
    assert load_config(_write(tmp_path, data)).counting.recount_cooldown_seconds == 0.0


@pytest.mark.parametrize("cooldown", [-0.1, -1, "fast", True])
def test_invalid_recount_cooldown_is_rejected(tmp_path: Path, cooldown: Any) -> None:
    data = _base()
    data["counting"]["recount_cooldown_seconds"] = cooldown
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("key", ["start", "end"])
@pytest.mark.parametrize("point", [[-0.01, 0.5], [0.5, 1.01], [1.5, 0.0], [0.2, -0.2]])
def test_line_point_outside_unit_interval_is_rejected(
    tmp_path: Path, key: str, point: list[float]
) -> None:
    data = _base()
    data["counting"]["line"][key] = point
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_line_on_the_frame_edge_is_accepted(tmp_path: Path) -> None:
    data = _base()
    data["counting"]["line"] = {"start": [0, 0], "end": [1, 1]}
    line = load_config(_write(tmp_path, data)).counting.line
    assert line.start == (0.0, 0.0)
    assert line.end == (1.0, 1.0)


def test_zero_length_counting_line_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["counting"]["line"]["end"] = data["counting"]["line"]["start"]
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize(
    "section",
    [
        "video",
        "detection",
        "tracking",
        "counting",
        "calibration",
        "speed",
        "wrong_way",
        "events",
        "event_bus",
        "event_storage",
        "api",
        "feeds",
        "soak",
        "load_test",
        "privacy",
        "debug",
        "benchmark",
    ],
)
def test_missing_section_is_rejected(tmp_path: Path, section: str) -> None:
    data = _base()
    del data[section]
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_calibration_reference_check_can_be_null(tmp_path: Path) -> None:
    data = _base()
    data["calibration"]["reference_check"] = None
    assert load_config(_write(tmp_path, data)).calibration.reference_check is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("image_points", [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]),
        ("image_points", [[0.1, 0.1], [0.1, 0.1], [0.3, 0.3], [0.4, 0.4]]),
        ("image_points", [[1.2, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]]),
        ("world_points_m", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        ("world_points_m", [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    ],
)
def test_invalid_calibration_points_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["calibration"][key] = value
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("window_seconds", 0),
        ("min_samples", 1),
        ("min_displacement_m", -0.1),
        ("max_plausible_kmh", 0),
        ("smoothing_alpha", 0),
        ("smoothing_alpha", 1.5),
        ("speed_limit_kmh", -10),
    ],
)
def test_invalid_speed_values_are_rejected(tmp_path: Path, key: str, value: Any) -> None:
    data = _base()
    data["speed"][key] = value
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_wrong_way_direction_is_normalized(tmp_path: Path) -> None:
    data = _base()
    data["wrong_way"]["lanes"][0]["allowed_direction"] = [3.0, 4.0]
    lane = load_config(_write(tmp_path, data)).wrong_way.lanes[0]
    assert lane.allowed_direction == pytest.approx((0.6, 0.8))


def test_wrong_way_rejects_bad_lanes_and_thresholds(tmp_path: Path) -> None:
    bad_empty = _base()
    bad_empty["wrong_way"]["lanes"] = []
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, bad_empty))

    bad_dup = _base()
    bad_dup["wrong_way"]["lanes"][1]["name"] = "far_lane"
    with pytest.raises(ConfigError, match="Duplicate"):
        load_config(_write(tmp_path, bad_dup))

    bad_dir = _base()
    bad_dir["wrong_way"]["lanes"][0]["allowed_direction"] = [0.0, 0.0]
    with pytest.raises(ConfigError, match="non-zero"):
        load_config(_write(tmp_path, bad_dir))

    bad_cos = _base()
    bad_cos["wrong_way"]["opposing_cos_threshold"] = 0.2
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, bad_cos))

    two_way = _base()
    two_way["wrong_way"]["road_type"] = "two_way"
    assert load_config(_write(tmp_path, two_way)).wrong_way.road_type == "two_way"

    bad_road = _base()
    bad_road["wrong_way"]["road_type"] = "both_ways"
    with pytest.raises(ConfigError, match="road_type"):
        load_config(_write(tmp_path, bad_road))


def test_events_optional_values(tmp_path: Path) -> None:
    data = _base()
    data["events"]["max_seconds"] = None
    data["events"]["save_evidence"] = False
    cfg = load_config(_write(tmp_path, data)).events
    assert cfg.max_seconds is None
    assert cfg.save_evidence is False


def test_invalid_events_save_evidence_is_rejected(tmp_path: Path) -> None:
    data = _base()
    data["events"]["save_evidence"] = "yes"
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_event_bus_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).event_bus
    assert cfg.backend == "redis"
    assert cfg.redis_url == "redis://localhost:6379/0"
    assert cfg.kafka_bootstrap == "127.0.0.1:9092"
    assert cfg.stream == "traffic:events"
    assert cfg.max_length == 10000
    assert cfg.publish_retry_seconds == 5.0


@pytest.mark.parametrize("camera_id", [None, "", "gate:1", "main gate", "cam\n", 7])
def test_invalid_camera_id_is_rejected(tmp_path: Path, camera_id: Any) -> None:
    data = _base()
    data["video"]["camera_id"] = camera_id
    with pytest.raises(ConfigError, match="video.camera_id"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("backend", "nats"),
        ("backend", None),
        ("redis_url", ""),
        ("redis_url", "http://localhost:6379"),
        ("stream", ""),
        ("stream", 5),
        ("max_length", 0),
        ("max_length", 1.5),
        ("max_length", True),
        ("publish_retry_seconds", 0),
        ("publish_retry_seconds", "soon"),
    ],
)
def test_invalid_event_bus_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["event_bus"][key] = value
    with pytest.raises(ConfigError, match=f"event_bus.{key}"):
        load_config(_write(tmp_path, data))


def test_event_storage_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).event_storage
    assert cfg.backend == "sqlite"
    assert cfg.db_path == Path("data/events.db")
    assert cfg.timescale_url == "postgresql://traffic@127.0.0.1:5432/traffic"
    assert cfg.group == "storage"
    assert cfg.consumer == "storage-1"
    assert cfg.batch_size == 100
    assert cfg.block_ms == 1000
    assert cfg.retry_seconds == 5.0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("db_path", None),
        ("db_path", ""),
        ("group", ""),
        ("consumer", ""),
        ("consumer", 1),
        ("batch_size", 0),
        ("batch_size", 1.5),
        ("block_ms", 0),
        ("block_ms", True),
        ("retry_seconds", 0),
        ("retry_seconds", "soon"),
    ],
)
def test_invalid_event_storage_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["event_storage"][key] = value
    with pytest.raises(ConfigError, match=f"event_storage.{key}"):
        load_config(_write(tmp_path, data))


def test_api_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).api
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8000
    assert cfg.default_limit == 50
    assert cfg.max_limit == 200
    assert cfg.default_bucket_seconds == 60
    assert cfg.dashboard_group == "dashboard"
    assert cfg.dashboard_consumer == "dashboard-1"
    assert cfg.live_block_ms == 1000
    assert cfg.recent_event_limit == 50


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("host", ""),
        ("host", 1),
        ("port", 0),
        ("port", 65536),
        ("port", 8000.5),
        ("default_limit", 0),
        ("max_limit", 0),
        ("default_bucket_seconds", 0),
        ("default_bucket_seconds", True),
        ("dashboard_group", ""),
        ("dashboard_consumer", ""),
        ("live_block_ms", 0),
        ("live_block_ms", 2001),
        ("recent_event_limit", 0),
    ],
)
def test_invalid_api_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["api"][key] = value
    with pytest.raises(ConfigError, match=f"api.{key}"):
        load_config(_write(tmp_path, data))


def test_api_default_limit_cannot_exceed_max_limit(tmp_path: Path) -> None:
    data = _base()
    data["api"]["default_limit"] = 201
    with pytest.raises(ConfigError, match="api.default_limit"):
        load_config(_write(tmp_path, data))


def test_api_recent_event_limit_cannot_exceed_max_limit(tmp_path: Path) -> None:
    data = _base()
    data["api"]["recent_event_limit"] = 201
    with pytest.raises(ConfigError, match="api.recent_event_limit"):
        load_config(_write(tmp_path, data))


def test_dashboard_group_must_differ_from_storage_group(tmp_path: Path) -> None:
    data = _base()
    data["api"]["dashboard_group"] = "storage"
    with pytest.raises(ConfigError, match="api.dashboard_group"):
        load_config(_write(tmp_path, data))


def test_feeds_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).feeds
    assert cfg.start_count == 2
    assert cfg.max_count == 8
    assert cfg.run_seconds == 30
    assert cfg.max_lag_s == 2.0
    assert cfg.min_fps_ratio == 0.5


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("start_count", 0),
        ("max_count", 0),
        ("queue_size", 0),
        ("run_seconds", 0),
        ("sample_seconds", -1),
        ("camera_prefix", ""),
        ("camera_prefix", "cam:1"),
        ("max_cpu_percent", 0),
        ("max_cpu_percent", 101),
        ("max_ram_mb", 0),
        ("max_lag_s", 0),
        ("min_fps_ratio", 0),
        ("min_fps_ratio", 1.5),
    ],
)
def test_invalid_feeds_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["feeds"][key] = value
    with pytest.raises(ConfigError, match=f"feeds.{key}"):
        load_config(_write(tmp_path, data))


def test_feeds_max_count_cannot_be_below_start_count(tmp_path: Path) -> None:
    data = _base()
    data["feeds"]["max_count"] = 1
    with pytest.raises(ConfigError, match="feeds.max_count"):
        load_config(_write(tmp_path, data))


def test_soak_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).soak
    assert cfg.duration_seconds == 3600
    assert cfg.sample_seconds == 10
    assert cfg.warmup_seconds == 300
    assert cfg.compare_window_seconds == 600
    assert cfg.max_rss_rise_mb == 80
    assert cfg.max_rss_rise_percent == 10
    assert cfg.report_path == Path("outputs/phase4/soak_report.md")
    assert cfg.samples_path == Path("outputs/phase4/soak_samples.jsonl")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("duration_seconds", 0),
        ("sample_seconds", 0),
        ("warmup_seconds", -1),
        ("compare_window_seconds", 0),
        ("max_rss_rise_mb", 0),
        ("max_rss_rise_percent", 0),
        ("max_rss_rise_percent", 101),
        ("report_path", ""),
        ("samples_path", ""),
    ],
)
def test_invalid_soak_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["soak"][key] = value
    with pytest.raises(ConfigError, match=f"soak.{key}"):
        load_config(_write(tmp_path, data))


def test_soak_duration_must_cover_warmup_and_two_windows(tmp_path: Path) -> None:
    data = _base()
    data["soak"]["duration_seconds"] = 1400
    with pytest.raises(ConfigError, match="soak.duration_seconds"):
        load_config(_write(tmp_path, data))


def test_profile_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).profile
    assert cfg.seconds == 60
    assert cfg.warmup_frames == 10
    assert cfg.stream == "traffic:profile"
    assert cfg.group == "profile-storage"
    assert cfg.consumer == "profile-storage-1"
    assert cfg.db_path == Path("outputs/phase5/profile_events.db")
    assert cfg.jsonl_path == Path("outputs/phase5/events.jsonl")
    assert cfg.report_path == Path("outputs/phase5/profile_report.md")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seconds", 0),
        ("warmup_frames", -1),
        ("stream", ""),
        ("group", ""),
        ("consumer", ""),
        ("db_path", ""),
        ("jsonl_path", ""),
        ("evidence_dir", ""),
        ("output_video", ""),
        ("report_path", ""),
    ],
)
def test_invalid_profile_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["profile"][key] = value
    with pytest.raises(ConfigError, match=f"profile.{key}"):
        load_config(_write(tmp_path, data))


def test_profile_stream_must_differ_from_event_bus_stream(tmp_path: Path) -> None:
    data = _base()
    data["profile"]["stream"] = "traffic:events"
    with pytest.raises(ConfigError, match="profile.stream"):
        load_config(_write(tmp_path, data))


def test_profile_db_must_differ_from_event_storage_db(tmp_path: Path) -> None:
    data = _base()
    data["profile"]["db_path"] = "data/events.db"
    with pytest.raises(ConfigError, match="profile.db_path"):
        load_config(_write(tmp_path, data))


def test_tensorrt_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).tensorrt
    assert cfg.spend_cap_usd == 0
    assert cfg.host == "colab_free"
    assert cfg.weights == Path("models/yolo26n_local.pt")
    assert cfg.max_batch == 8
    assert cfg.partial_batch == "run"
    assert cfg.phase3_map50 == 0.3423
    assert cfg.pack_dir == Path("outputs/phase5/colab_pack")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("spend_cap_usd", -1),
        ("spend_cap_usd", 5),
        ("host", "runpod"),
        ("host", ""),
        ("max_batch", 0),
        ("imgsz", 0),
        ("frames", 0),
        ("warmup", -1),
        ("partial_batch", "wait"),
        ("phase3_map50", 1.5),
        ("weights", ""),
        ("engine", ""),
        ("report_path", ""),
        ("pack_dir", ""),
    ],
)
def test_invalid_tensorrt_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["tensorrt"][key] = value
    with pytest.raises(ConfigError, match=f"tensorrt.{key}"):
        load_config(_write(tmp_path, data))


def test_load_test_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).load_test
    assert cfg.spend_cap_usd == 0
    assert cfg.host == "colab_free"
    assert cfg.feed_counts == (10, 25, 50, 100)
    assert cfg.max_batch == 8
    assert cfg.partial_batch == "pad"
    assert cfg.start_workers == 1
    assert cfg.max_workers == 2
    assert cfg.engine == Path("models/yolo26n_local_fp16.engine")
    assert cfg.report_path == Path("outputs/phase5/load_test_report.md")
    assert cfg.pack_dir == Path("outputs/phase5/load_test_pack")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("spend_cap_usd", -1),
        ("spend_cap_usd", 5),
        ("host", "runpod"),
        ("host", ""),
        ("feed_counts", []),
        ("feed_counts", [10, 10]),
        ("feed_counts", [25, 10]),
        ("feed_counts", [0, 10]),
        ("queue_size", 0),
        ("run_seconds", 0),
        ("max_batch", 0),
        ("partial_batch", "wait"),
        ("start_workers", 0),
        ("max_workers", 0),
        ("gpu_idle_percent", 0),
        ("gpu_idle_percent", 101),
        ("max_p95_lag_s", 0),
        ("max_drop_ratio", 1.5),
        ("min_fps_ratio", 1.5),
        ("weights", ""),
        ("engine", ""),
        ("report_path", ""),
        ("pack_dir", ""),
    ],
)
def test_invalid_load_test_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["load_test"][key] = value
    with pytest.raises(ConfigError, match=f"load_test.{key}"):
        load_config(_write(tmp_path, data))


def test_privacy_values_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, _base())).privacy
    assert cfg.demo_seconds == 120
    assert cfg.plate_class == "license_plate"
    assert cfg.blur_kernel == 31
    assert cfg.box_expand == 1.25
    assert cfg.charts_dir == Path("outputs/phase5/charts")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("demo_seconds", 0),
        ("face_confidence", 0),
        ("face_confidence", 1),
        ("plate_confidence", 1.5),
        ("plate_max_area_fraction", 0),
        ("plate_max_area_fraction", 1.5),
        ("box_expand", 0.5),
        ("blur_kernel", 30),
        ("blur_kernel", 1),
        ("face_weights", ""),
        ("plate_weights", ""),
        ("output_video", ""),
        ("healthy_drop_ratio", 0),
        ("healthy_drop_ratio", 1.5),
        ("feeds_for_cost", 0),
    ],
)
def test_invalid_privacy_values_are_rejected(
    tmp_path: Path, key: str, value: Any
) -> None:
    data = _base()
    data["privacy"][key] = value
    with pytest.raises(ConfigError, match=f"privacy.{key}"):
        load_config(_write(tmp_path, data))


def test_load_test_max_workers_cannot_be_below_start_workers(tmp_path: Path) -> None:
    data = _base()
    data["load_test"]["start_workers"] = 2
    data["load_test"]["max_workers"] = 1
    with pytest.raises(ConfigError, match="load_test.max_workers"):
        load_config(_write(tmp_path, data))


def test_tensorrt_batch_sizes_cannot_exceed_max_batch(tmp_path: Path) -> None:
    data = _base()
    data["tensorrt"]["batch_sizes"] = [1, 16]
    with pytest.raises(ConfigError, match="tensorrt.batch_sizes"):
        load_config(_write(tmp_path, data))


def test_missing_config_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "absent.yaml")


def test_repo_config_loads() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml")
    assert config.detection.weights == Path("models/yolo26n_local_openvino_model")
    assert config.detection.classes == (
        "car",
        "motorcycle",
        "bus",
        "truck",
        "rickshaw",
        "qingqi",
        "van",
        "ambulance",
    )
    assert config.counting.positive_direction == "leftward"
    assert config.counting.negative_direction == "rightward"
    assert config.counting.recount_cooldown_seconds == 1.0
    assert config.video.time_scale == 1.30
    assert len(config.calibration.image_points) == 4
    assert len(config.wrong_way.lanes) == 2
    assert config.wrong_way.road_type == "two_way"
    assert config.detection.drop_edge_blobs.enabled is True
    assert config.detection.drop_edge_blobs.edge == "left"
    assert config.detection.drop_edge_blobs.max_gap_fraction == 0.02
    assert config.detection.drop_edge_blobs.min_bottom_fraction == 0.92
    assert config.detection.drop_edge_blobs.min_area_fraction == 0.10
    assert config.video.camera_id == "cctv_main"
    assert config.event_bus.backend == "redis"
    assert config.event_bus.stream == "traffic:events"
    assert config.event_storage.db_path == Path("data/events.db")
    assert config.event_storage.consumer == "storage-1"
    assert config.api.host == "127.0.0.1"
    assert config.api.port == 8000
    assert config.api.default_limit == 50
    assert config.api.max_limit == 200
    assert config.api.default_bucket_seconds == 60
    assert config.api.dashboard_group == "dashboard"
    assert config.api.dashboard_consumer == "dashboard-1"
    assert config.api.live_block_ms == 1000
    assert config.api.recent_event_limit == 50
    assert config.feeds.start_count == 2
    assert config.feeds.queue_size == 2
    assert config.feeds.camera_prefix == "cam"
    assert config.feeds.report_path == Path("outputs/phase4/feeds_report.md")
    assert config.soak.duration_seconds == 3600
    assert config.soak.warmup_seconds == 300
    assert config.soak.compare_window_seconds == 600
    assert config.soak.report_path == Path("outputs/phase4/soak_report.md")
    assert config.soak.samples_path == Path("outputs/phase4/soak_samples.jsonl")
    assert config.profile.seconds == 60
    assert config.profile.warmup_frames == 10
    assert config.profile.stream == "traffic:profile"
    assert config.profile.db_path == Path("outputs/phase5/profile_events.db")
    assert config.profile.report_path == Path("outputs/phase5/profile_report.md")
    assert config.tensorrt.spend_cap_usd == 0
    assert config.tensorrt.host == "colab_free"
    assert config.tensorrt.max_batch == 8
    assert config.tensorrt.batch_sizes == (1, 2, 4, 8)
    assert config.tensorrt.engine == Path("models/yolo26n_local_fp16.engine")
    assert config.backends.spend_cap_usd == 0
    assert config.backends.host == "colab_free"
    assert config.backends.pack_dir == Path("outputs/phase5/backends_pack")
    assert config.load_test.spend_cap_usd == 0
    assert config.load_test.host == "colab_free"
    assert config.load_test.feed_counts == (10, 25, 50, 100)
    assert config.load_test.partial_batch == "pad"
    assert config.load_test.report_path == Path("outputs/phase5/load_test_report.md")
    assert config.load_test.pack_dir == Path("outputs/phase5/load_test_pack")
    assert config.privacy.demo_seconds == 120
    assert config.privacy.face_weights == Path("models/face_detection_yunet_2026may.onnx")
    assert config.privacy.plate_weights == Path("models/license_plate_detector.pt")
    assert config.privacy.plate_confidence == 0.10
    assert config.privacy.plate_max_area_fraction == 0.03
    assert config.privacy.output_video == Path("outputs/phase5/demo_2min.mp4")
    assert config.privacy.feeds_for_cost == 100
    assert config.event_storage.backend == "sqlite"
    assert config.detection.weights == Path("models/yolo26n_local_openvino_model")
    assert config.detection.device == "cpu"
