"""Load pipeline settings from YAML."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a config file is missing a value or has an invalid one."""


@dataclass(frozen=True)
class VideoConfig:
    camera_id: str
    path: Path
    stride: int
    resize_width: int | None
    max_frames: int | None
    time_scale: float


@dataclass(frozen=True)
class EdgeBlobFilterConfig:
    """Drop large boxes that sit on one frame edge and reach the bottom."""

    enabled: bool
    edge: str
    max_gap_fraction: float
    min_bottom_fraction: float
    min_area_fraction: float


@dataclass(frozen=True)
class DetectionConfig:
    weights: Path
    classes: tuple[str, ...]
    confidence: float
    imgsz: int
    device: str
    drop_edge_blobs: EdgeBlobFilterConfig


@dataclass(frozen=True)
class TrackingConfig:
    activation_confidence: float
    high_confidence: float
    match_iou: float
    min_consecutive_frames: int
    lost_track_seconds: float
    short_track_seconds: float


@dataclass(frozen=True)
class DebugConfig:
    detections_dir: Path
    sample_frames: int
    tracking_video: Path
    tracking_max_seconds: float | None


@dataclass(frozen=True)
class BenchmarkConfig:
    models: tuple[Path, ...]
    frames: int
    warmup: int
    match_iou: float


@dataclass(frozen=True)
class LineConfig:
    """A line across the road, in fractions of the frame width and height."""

    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class CountingConfig:
    line: LineConfig
    positive_direction: str
    negative_direction: str
    recount_cooldown_seconds: float
    max_seconds: float | None
    output_video: Path


@dataclass(frozen=True)
class ReferenceCheckConfig:
    """Two image points (fractions) and their known real-world distance."""

    start: tuple[float, float]
    end: tuple[float, float]
    expected_meters: float


@dataclass(frozen=True)
class CalibrationConfig:
    """4-point road homography: normalized image corners -> road meters."""

    image_points: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]
    world_points_m: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]
    reference_check: ReferenceCheckConfig | None
    debug_image: Path


@dataclass(frozen=True)
class SpeedConfig:
    window_seconds: float
    min_samples: int
    min_displacement_m: float
    max_plausible_kmh: float
    smoothing_alpha: float
    speed_limit_kmh: float | None


@dataclass(frozen=True)
class LaneConfig:
    """One lane polygon (normalized image fractions) and allowed road-meter heading."""

    name: str
    polygon: tuple[tuple[float, float], ...]
    allowed_direction: tuple[float, float]


@dataclass(frozen=True)
class WrongWayConfig:
    lanes: tuple[LaneConfig, ...]
    min_consecutive_frames: int
    min_step_m: float
    min_total_distance_m: float
    opposing_cos_threshold: float
    road_type: str


@dataclass(frozen=True)
class EventsConfig:
    jsonl_path: Path
    evidence_dir: Path
    save_evidence: bool
    output_video: Path
    topdown_image: Path
    max_seconds: float | None


@dataclass(frozen=True)
class EventBusConfig:
    """Which event bus to use, and how many events its stream retains."""

    backend: str
    redis_url: str
    kafka_bootstrap: str
    stream: str
    max_length: int
    publish_retry_seconds: float


@dataclass(frozen=True)
class EventStorageConfig:
    """Where the storage consumer saves events, and how it reads them from the bus."""

    backend: str
    db_path: Path
    timescale_url: str
    group: str
    consumer: str
    batch_size: int
    block_ms: int
    retry_seconds: float


@dataclass(frozen=True)
class ApiConfig:
    """HTTP bind address, query defaults, and live dashboard settings."""

    host: str
    port: int
    default_limit: int
    max_limit: int
    default_bucket_seconds: int
    dashboard_group: str
    dashboard_consumer: str
    live_block_ms: int
    recent_event_limit: int


@dataclass(frozen=True)
class FeedsConfig:
    """Simulated multi-feed load test: queues, run length, and saturation limits."""

    start_count: int
    max_count: int
    queue_size: int
    run_seconds: float
    sample_seconds: float
    camera_prefix: str
    max_cpu_percent: float
    max_ram_mb: float
    max_lag_s: float
    min_fps_ratio: float
    output_dir: Path
    report_path: Path


@dataclass(frozen=True)
class SoakConfig:
    """Wall-clock demo soak: duration, RSS sampling, and the allowed rise."""

    duration_seconds: float
    sample_seconds: float
    warmup_seconds: float
    compare_window_seconds: float
    max_rss_rise_mb: float
    max_rss_rise_percent: float
    report_path: Path
    samples_path: Path


@dataclass(frozen=True)
class ProfileConfig:
    """Stage timing for one isolated pipeline profile run."""

    seconds: float
    warmup_frames: int
    stream: str
    group: str
    consumer: str
    db_path: Path
    jsonl_path: Path
    evidence_dir: Path
    output_video: Path
    report_path: Path


@dataclass(frozen=True)
class TensorRTConfig:
    """Phase 5.2 GPU export and benchmark settings. Local demo stays on CPU."""

    spend_cap_usd: float
    host: str
    weights: Path
    engine: Path
    imgsz: int
    max_batch: int
    batch_sizes: tuple[int, ...]
    warmup: int
    frames: int
    partial_batch: str
    report_path: Path
    eval_report_json: Path
    eval_report_md: Path
    phase3_map50: float
    pack_dir: Path


@dataclass(frozen=True)
class BackendsConfig:
    """Phase 5.3 Kafka and TimescaleDB check. Local demo stays on Redis and SQLite."""

    spend_cap_usd: float
    host: str
    pack_dir: Path
    report_path: Path


@dataclass(frozen=True)
class LoadTestConfig:
    """Phase 5.4 GPU load test. Local demo stays on OpenVINO CPU."""

    spend_cap_usd: float
    host: str
    feed_counts: tuple[int, ...]
    queue_size: int
    run_seconds: float
    sample_seconds: float
    camera_prefix: str
    max_batch: int
    partial_batch: str
    weights: Path
    engine: Path
    imgsz: int
    start_workers: int
    max_workers: int
    gpu_idle_percent: float
    max_p95_lag_s: float
    max_drop_ratio: float
    min_fps_ratio: float
    output_dir: Path
    report_path: Path
    pack_dir: Path


@dataclass(frozen=True)
class PrivacyConfig:
    """Publish-time face and plate blur for the Phase 5.5 demo clip."""

    demo_seconds: float
    face_weights: Path
    plate_weights: Path
    plate_class: str
    face_confidence: float
    face_nms: float
    face_top_k: int
    plate_confidence: float
    plate_max_area_fraction: float
    imgsz: int
    device: str
    box_expand: float
    blur_kernel: int
    annotated_video: Path
    jsonl_path: Path
    evidence_dir: Path
    topdown_image: Path
    output_video: Path
    report_path: Path
    charts_dir: Path
    profile_report: Path
    tensorrt_report: Path
    load_test_report: Path
    healthy_drop_ratio: float
    feeds_for_cost: int


@dataclass(frozen=True)
class PipelineConfig:
    video: VideoConfig
    detection: DetectionConfig
    tracking: TrackingConfig
    counting: CountingConfig
    calibration: CalibrationConfig
    speed: SpeedConfig
    wrong_way: WrongWayConfig
    events: EventsConfig
    event_bus: EventBusConfig
    event_storage: EventStorageConfig
    api: ApiConfig
    feeds: FeedsConfig
    soak: SoakConfig
    profile: ProfileConfig
    tensorrt: TensorRTConfig
    backends: BackendsConfig
    load_test: LoadTestConfig
    privacy: PrivacyConfig
    debug: DebugConfig
    benchmark: BenchmarkConfig


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a mapping of sections")

    detection = _parse_detection(_section(raw, "detection"))
    tracking = _parse_tracking(_section(raw, "tracking"))
    _check_tracking_thresholds(detection, tracking)
    storage = _parse_event_storage(_section(raw, "event_storage"))
    api = _parse_api(_section(raw, "api"))
    if api.dashboard_group == storage.group:
        raise ConfigError(
            "api.dashboard_group must differ from event_storage.group, "
            f"got {api.dashboard_group!r}"
        )
    event_bus = _parse_event_bus(_section(raw, "event_bus"))
    profile = _parse_profile(_section(raw, "profile"))
    if profile.stream == event_bus.stream:
        raise ConfigError(
            "profile.stream must differ from event_bus.stream, "
            f"got {profile.stream!r}"
        )
    if profile.db_path == storage.db_path:
        raise ConfigError(
            "profile.db_path must differ from event_storage.db_path, "
            f"got {profile.db_path}"
        )
    return PipelineConfig(
        video=_parse_video(_section(raw, "video")),
        detection=detection,
        tracking=tracking,
        counting=_parse_counting(_section(raw, "counting")),
        calibration=_parse_calibration(_section(raw, "calibration")),
        speed=_parse_speed(_section(raw, "speed")),
        wrong_way=_parse_wrong_way(_section(raw, "wrong_way")),
        events=_parse_events(_section(raw, "events")),
        event_bus=event_bus,
        event_storage=storage,
        api=api,
        feeds=_parse_feeds(_section(raw, "feeds")),
        soak=_parse_soak(_section(raw, "soak")),
        profile=profile,
        tensorrt=_parse_tensorrt(_section(raw, "tensorrt")),
        backends=_parse_backends(_section(raw, "backends")),
        load_test=_parse_load_test(_section(raw, "load_test")),
        privacy=_parse_privacy(_section(raw, "privacy")),
        debug=_parse_debug(_section(raw, "debug")),
        benchmark=_parse_benchmark(_section(raw, "benchmark")),
    )


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Config needs a '{name}' section")
    return section


def _parse_video(video: dict[str, Any]) -> VideoConfig:
    camera_id = video.get("camera_id")
    # Event IDs join their parts with ":", so the camera ID must not contain one.
    if not isinstance(camera_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", camera_id):
        raise ConfigError(
            "video.camera_id is required and may use only letters, digits, - and _, "
            f"got {camera_id!r}"
        )
    return VideoConfig(
        camera_id=camera_id,
        path=_required_path(video, "video", "path"),
        stride=_positive_int(video, "video", "stride", default=1),
        resize_width=_optional_positive_int(video, "video", "resize_width"),
        max_frames=_optional_positive_int(video, "video", "max_frames"),
        time_scale=_positive_float(video, "video", "time_scale", 1.0),
    )


def _parse_detection(detection: dict[str, Any]) -> DetectionConfig:
    classes = detection.get("classes")
    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(name, str) and name for name in classes)
    ):
        raise ConfigError("detection.classes must be a non-empty list of class names")

    confidence = detection.get("confidence", 0.25)
    if (
        not isinstance(confidence, int | float)
        or isinstance(confidence, bool)
        or not 0 < confidence < 1
    ):
        raise ConfigError(
            f"detection.confidence must be between 0 and 1, got {confidence!r}"
        )

    device = detection.get("device", "cpu")
    if not isinstance(device, str) or not device:
        raise ConfigError("detection.device must be a non-empty string")

    return DetectionConfig(
        weights=_required_path(detection, "detection", "weights"),
        classes=tuple(classes),
        confidence=float(confidence),
        imgsz=_positive_int(detection, "detection", "imgsz", default=640),
        device=device,
        drop_edge_blobs=_parse_edge_blob_filter(detection.get("drop_edge_blobs")),
    )


def _parse_edge_blob_filter(raw: Any) -> EdgeBlobFilterConfig:
    if raw is None:
        return EdgeBlobFilterConfig(
            enabled=False,
            edge="left",
            max_gap_fraction=0.02,
            min_bottom_fraction=0.92,
            min_area_fraction=0.10,
        )
    if not isinstance(raw, dict):
        raise ConfigError("detection.drop_edge_blobs must be a mapping or omitted")

    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError(
            f"detection.drop_edge_blobs.enabled must be a boolean, got {enabled!r}"
        )
    edge = raw.get("edge", "left")
    if edge not in {"left", "right", "top", "bottom"}:
        raise ConfigError(
            "detection.drop_edge_blobs.edge must be left, right, top or bottom, "
            f"got {edge!r}"
        )
    return EdgeBlobFilterConfig(
        enabled=enabled,
        edge=str(edge),
        max_gap_fraction=_unit_interval(
            raw, "detection.drop_edge_blobs", "max_gap_fraction", 0.02
        ),
        min_bottom_fraction=_unit_interval(
            raw, "detection.drop_edge_blobs", "min_bottom_fraction", 0.92
        ),
        min_area_fraction=_unit_interval(
            raw, "detection.drop_edge_blobs", "min_area_fraction", 0.10
        ),
    )


def _parse_tracking(tracking: dict[str, Any]) -> TrackingConfig:
    name = "tracking"
    return TrackingConfig(
        activation_confidence=_fraction(tracking, name, "activation_confidence", 0.4),
        high_confidence=_fraction(tracking, name, "high_confidence", 0.5),
        match_iou=_fraction(tracking, name, "match_iou", 0.1),
        min_consecutive_frames=_positive_int(
            tracking, name, "min_consecutive_frames", default=2
        ),
        lost_track_seconds=_positive_float(tracking, name, "lost_track_seconds", 1.0),
        short_track_seconds=_positive_float(tracking, name, "short_track_seconds", 1.0),
    )


def _check_tracking_thresholds(
    detection: DetectionConfig, tracking: TrackingConfig
) -> None:
    if tracking.high_confidence < detection.confidence:
        raise ConfigError(
            f"tracking.high_confidence ({tracking.high_confidence}) is below "
            f"detection.confidence ({detection.confidence}); the detector never "
            "returns such boxes"
        )
    if tracking.activation_confidence < tracking.high_confidence:
        raise ConfigError(
            f"tracking.activation_confidence ({tracking.activation_confidence}) is "
            f"below tracking.high_confidence ({tracking.high_confidence}); only "
            "first-pass boxes can start a track, so it would have no effect"
        )


def _parse_counting(counting: dict[str, Any]) -> CountingConfig:
    line = counting.get("line")
    if not isinstance(line, dict):
        raise ConfigError("counting.line is required")
    directions = counting.get("directions")
    if not isinstance(directions, dict):
        raise ConfigError("counting.directions is required")

    start = _unit_point(line, "counting.line", "start")
    end = _unit_point(line, "counting.line", "end")
    if start == end:
        raise ConfigError("counting.line start and end must be different points")

    positive = _direction_name(directions, "positive")
    negative = _direction_name(directions, "negative")
    if positive == negative:
        raise ConfigError("counting.directions.positive and negative must differ")

    max_seconds = counting.get("max_seconds")
    return CountingConfig(
        line=LineConfig(start, end),
        positive_direction=positive,
        negative_direction=negative,
        recount_cooldown_seconds=_non_negative_float(
            counting, "counting", "recount_cooldown_seconds", 0.0
        ),
        max_seconds=(
            None
            if max_seconds is None
            else _positive_float(counting, "counting", "max_seconds", 0.0)
        ),
        output_video=_required_path(counting, "counting", "output_video"),
    )


def _direction_name(directions: dict[str, Any], key: str) -> str:
    value = directions.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"counting.directions.{key} must be a non-empty name")
    return value


def _unit_point(
    section: dict[str, Any], name: str, key: str
) -> tuple[float, float]:
    value = section.get(key)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(_is_number(item) and 0 <= item <= 1 for item in value)
    ):
        raise ConfigError(
            f"{name}.{key} must be [x, y] with each value from 0 to 1, got {value!r}"
        )
    return float(value[0]), float(value[1])


def _parse_calibration(calibration: dict[str, Any]) -> CalibrationConfig:
    image_raw = calibration.get("image_points")
    world_raw = calibration.get("world_points_m")
    if not isinstance(image_raw, list) or len(image_raw) != 4:
        raise ConfigError("calibration.image_points must list exactly 4 [x, y] points")
    if not isinstance(world_raw, list) or len(world_raw) != 4:
        raise ConfigError("calibration.world_points_m must list exactly 4 [x, y] points")

    image_points = tuple(
        _check_unit_point(point, f"calibration.image_points[{idx}]")
        for idx, point in enumerate(image_raw)
    )
    world_points = tuple(
        _check_xy_point(point, f"calibration.world_points_m[{idx}]")
        for idx, point in enumerate(world_raw)
    )
    if len(set(image_points)) != 4:
        raise ConfigError("calibration.image_points must be 4 distinct points")
    if len(set(world_points)) != 4:
        raise ConfigError("calibration.world_points_m must be 4 distinct points")

    ref_raw = calibration.get("reference_check")
    reference_check: ReferenceCheckConfig | None = None
    if ref_raw is not None:
        if not isinstance(ref_raw, dict):
            raise ConfigError("calibration.reference_check must be a mapping or null")
        start = _unit_point(ref_raw, "calibration.reference_check", "start")
        end = _unit_point(ref_raw, "calibration.reference_check", "end")
        if start == end:
            raise ConfigError("calibration.reference_check start and end must differ")
        expected = _positive_float(
            ref_raw, "calibration.reference_check", "expected_meters", 0.0
        )
        reference_check = ReferenceCheckConfig(
            start=start, end=end, expected_meters=expected
        )

    return CalibrationConfig(
        image_points=(
            image_points[0],
            image_points[1],
            image_points[2],
            image_points[3],
        ),
        world_points_m=(
            world_points[0],
            world_points[1],
            world_points[2],
            world_points[3],
        ),
        reference_check=reference_check,
        debug_image=_required_path(calibration, "calibration", "debug_image"),
    )


def _parse_speed(speed: dict[str, Any]) -> SpeedConfig:
    name = "speed"
    min_samples = _positive_int(speed, name, "min_samples", default=3)
    if min_samples < 2:
        raise ConfigError(f"speed.min_samples must be >= 2, got {min_samples!r}")
    alpha = speed.get("smoothing_alpha", 0.35)
    if not _is_number(alpha) or not 0 < alpha <= 1:
        raise ConfigError(f"speed.smoothing_alpha must be in (0, 1], got {alpha!r}")
    limit_raw = speed.get("speed_limit_kmh")
    speed_limit = (
        None
        if limit_raw is None
        else _positive_float(speed, name, "speed_limit_kmh", 0.0)
    )
    return SpeedConfig(
        window_seconds=_positive_float(speed, name, "window_seconds", 0.8),
        min_samples=min_samples,
        min_displacement_m=_non_negative_float(speed, name, "min_displacement_m", 0.5),
        max_plausible_kmh=_positive_float(speed, name, "max_plausible_kmh", 140.0),
        smoothing_alpha=float(alpha),
        speed_limit_kmh=speed_limit,
    )


def _parse_wrong_way(wrong_way: dict[str, Any]) -> WrongWayConfig:
    lanes_raw = wrong_way.get("lanes")
    if not isinstance(lanes_raw, list) or not lanes_raw:
        raise ConfigError("wrong_way.lanes must be a non-empty list of lanes")

    lanes: list[LaneConfig] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(lanes_raw):
        prefix = f"wrong_way.lanes[{idx}]"
        if not isinstance(item, dict):
            raise ConfigError(f"{prefix} must be a mapping")
        lane_name = item.get("name")
        if not isinstance(lane_name, str) or not lane_name:
            raise ConfigError(f"{prefix}.name must be a non-empty string")
        if lane_name in seen_names:
            raise ConfigError(f"Duplicate lane name in wrong_way.lanes: {lane_name!r}")
        seen_names.add(lane_name)

        poly_raw = item.get("polygon")
        if not isinstance(poly_raw, list) or len(poly_raw) < 3:
            raise ConfigError(f"{prefix}.polygon must list at least 3 [x, y] points")
        polygon = tuple(
            _check_unit_point(pt, f"{prefix}.polygon[{p_idx}]")
            for p_idx, pt in enumerate(poly_raw)
        )

        dx, dy = _check_xy_point(item.get("allowed_direction"), f"{prefix}.allowed_direction")
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            raise ConfigError(f"{prefix}.allowed_direction must be a non-zero vector")
        lanes.append(
            LaneConfig(
                name=lane_name,
                polygon=polygon,
                allowed_direction=(dx / norm, dy / norm),
            )
        )

    cos_threshold = wrong_way.get("opposing_cos_threshold", -0.5)
    if not _is_number(cos_threshold) or not -1.0 < cos_threshold < 0.0:
        raise ConfigError(
            "wrong_way.opposing_cos_threshold must be between -1 and 0, "
            f"got {cos_threshold!r}"
        )

    road_type = wrong_way.get("road_type", "one_way")
    if road_type not in {"one_way", "two_way"}:
        raise ConfigError(
            "wrong_way.road_type must be 'one_way' or 'two_way', "
            f"got {road_type!r}"
        )

    return WrongWayConfig(
        lanes=tuple(lanes),
        min_consecutive_frames=_positive_int(
            wrong_way, "wrong_way", "min_consecutive_frames", default=5
        ),
        min_step_m=_non_negative_float(wrong_way, "wrong_way", "min_step_m", 0.15),
        min_total_distance_m=_non_negative_float(
            wrong_way, "wrong_way", "min_total_distance_m", 1.5
        ),
        opposing_cos_threshold=float(cos_threshold),
        road_type=str(road_type),
    )


def _parse_events(events: dict[str, Any]) -> EventsConfig:
    save_evidence = events.get("save_evidence", True)
    if not isinstance(save_evidence, bool):
        raise ConfigError(
            f"events.save_evidence must be a boolean, got {save_evidence!r}"
        )
    max_seconds = events.get("max_seconds")
    return EventsConfig(
        jsonl_path=_required_path(events, "events", "jsonl_path"),
        evidence_dir=_required_path(events, "events", "evidence_dir"),
        save_evidence=save_evidence,
        output_video=_required_path(events, "events", "output_video"),
        topdown_image=_required_path(events, "events", "topdown_image"),
        max_seconds=(
            None
            if max_seconds is None
            else _positive_float(events, "events", "max_seconds", 0.0)
        ),
    )


def _parse_event_bus(event_bus: dict[str, Any]) -> EventBusConfig:
    name = "event_bus"
    backend = event_bus.get("backend", "memory")
    if backend not in {"memory", "redis", "kafka"}:
        raise ConfigError(
            "event_bus.backend must be 'memory', 'redis' or 'kafka', "
            f"got {backend!r}"
        )
    redis_url = _non_empty_str(
        event_bus, name, "redis_url", "redis://127.0.0.1:6379/0"
    )
    if not redis_url.startswith(("redis://", "rediss://")):
        # The value is left out of the message because a URL can hold a password.
        raise ConfigError("event_bus.redis_url must start with redis:// or rediss://")
    kafka_bootstrap = _non_empty_str(
        event_bus, name, "kafka_bootstrap", "127.0.0.1:9092"
    )
    return EventBusConfig(
        backend=str(backend),
        redis_url=redis_url,
        kafka_bootstrap=kafka_bootstrap,
        stream=_non_empty_str(event_bus, name, "stream", "traffic:events"),
        max_length=_positive_int(event_bus, name, "max_length", default=10000),
        publish_retry_seconds=_positive_float(
            event_bus, name, "publish_retry_seconds", 10.0
        ),
    )


def _parse_event_storage(storage: dict[str, Any]) -> EventStorageConfig:
    name = "event_storage"
    backend = storage.get("backend", "sqlite")
    if backend not in {"sqlite", "timescale"}:
        raise ConfigError(
            f"event_storage.backend must be 'sqlite' or 'timescale', got {backend!r}"
        )
    timescale_url = _non_empty_str(
        storage,
        name,
        "timescale_url",
        "postgresql://traffic@127.0.0.1:5432/traffic",
    )
    if not timescale_url.startswith(("postgresql://", "postgres://")):
        raise ConfigError(
            "event_storage.timescale_url must start with postgresql:// or postgres://"
        )
    return EventStorageConfig(
        backend=str(backend),
        db_path=_required_path(storage, name, "db_path"),
        timescale_url=timescale_url,
        group=_non_empty_str(storage, name, "group", "storage"),
        consumer=_non_empty_str(storage, name, "consumer", "storage-1"),
        batch_size=_positive_int(storage, name, "batch_size", default=100),
        block_ms=_positive_int(storage, name, "block_ms", default=1000),
        retry_seconds=_positive_float(storage, name, "retry_seconds", 5.0),
    )


def _parse_api(api: dict[str, Any]) -> ApiConfig:
    name = "api"
    port = _positive_int(api, name, "port", default=8000)
    if port > 65535:
        raise ConfigError(f"api.port must be from 1 to 65535, got {port!r}")
    default_limit = _positive_int(api, name, "default_limit", default=50)
    max_limit = _positive_int(api, name, "max_limit", default=200)
    if default_limit > max_limit:
        raise ConfigError(
            f"api.default_limit must be <= api.max_limit, got {default_limit} > {max_limit}"
        )
    recent_event_limit = _positive_int(api, name, "recent_event_limit", default=50)
    if recent_event_limit > max_limit:
        raise ConfigError(
            "api.recent_event_limit must be <= api.max_limit, "
            f"got {recent_event_limit} > {max_limit}"
        )
    live_block_ms = _positive_int(api, name, "live_block_ms", default=1000)
    # Redis reads are sliced at 2 s so they finish before the 5 s socket timeout.
    if live_block_ms > 2000:
        raise ConfigError(f"api.live_block_ms must be <= 2000, got {live_block_ms}")
    dashboard_group = _non_empty_str(api, name, "dashboard_group", "dashboard")
    return ApiConfig(
        host=_non_empty_str(api, name, "host", "127.0.0.1"),
        port=port,
        default_limit=default_limit,
        max_limit=max_limit,
        default_bucket_seconds=_positive_int(
            api, name, "default_bucket_seconds", default=60
        ),
        dashboard_group=dashboard_group,
        dashboard_consumer=_non_empty_str(
            api, name, "dashboard_consumer", "dashboard-1"
        ),
        live_block_ms=live_block_ms,
        recent_event_limit=recent_event_limit,
    )


def _parse_feeds(feeds: dict[str, Any]) -> FeedsConfig:
    name = "feeds"
    start_count = _positive_int(feeds, name, "start_count", default=2)
    max_count = _positive_int(feeds, name, "max_count", default=8)
    if max_count < start_count:
        raise ConfigError(
            f"feeds.max_count must be >= feeds.start_count, got {max_count} < {start_count}"
        )
    camera_prefix = _non_empty_str(feeds, name, "camera_prefix", "cam")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", camera_prefix):
        raise ConfigError(
            "feeds.camera_prefix may use only letters, digits, - and _, "
            f"got {camera_prefix!r}"
        )
    max_cpu_percent = _positive_float(feeds, name, "max_cpu_percent", 90.0)
    if max_cpu_percent > 100:
        raise ConfigError(
            f"feeds.max_cpu_percent must be <= 100, got {max_cpu_percent!r}"
        )
    min_fps_ratio = _positive_float(feeds, name, "min_fps_ratio", 0.5)
    if min_fps_ratio > 1:
        raise ConfigError(f"feeds.min_fps_ratio must be <= 1, got {min_fps_ratio!r}")
    return FeedsConfig(
        start_count=start_count,
        max_count=max_count,
        queue_size=_positive_int(feeds, name, "queue_size", default=2),
        run_seconds=_positive_float(feeds, name, "run_seconds", 30.0),
        sample_seconds=_positive_float(feeds, name, "sample_seconds", 1.0),
        camera_prefix=camera_prefix,
        max_cpu_percent=max_cpu_percent,
        max_ram_mb=_positive_float(feeds, name, "max_ram_mb", 6000.0),
        max_lag_s=_positive_float(feeds, name, "max_lag_s", 2.0),
        min_fps_ratio=min_fps_ratio,
        output_dir=_required_path(feeds, name, "output_dir"),
        report_path=_required_path(feeds, name, "report_path"),
    )


def _parse_profile(profile: dict[str, Any]) -> ProfileConfig:
    name = "profile"
    warmup_frames = profile.get("warmup_frames", 10)
    if (
        not isinstance(warmup_frames, int)
        or isinstance(warmup_frames, bool)
        or warmup_frames < 0
    ):
        raise ConfigError(
            f"{name}.warmup_frames must be an integer >= 0, got {warmup_frames!r}"
        )
    return ProfileConfig(
        seconds=_positive_float(profile, name, "seconds", 60.0),
        warmup_frames=warmup_frames,
        stream=_non_empty_str(profile, name, "stream", "traffic:profile"),
        group=_non_empty_str(profile, name, "group", "profile-storage"),
        consumer=_non_empty_str(profile, name, "consumer", "profile-storage-1"),
        db_path=_required_path(profile, name, "db_path"),
        jsonl_path=_required_path(profile, name, "jsonl_path"),
        evidence_dir=_required_path(profile, name, "evidence_dir"),
        output_video=_required_path(profile, name, "output_video"),
        report_path=_required_path(profile, name, "report_path"),
    )


def _parse_tensorrt(tensorrt: dict[str, Any]) -> TensorRTConfig:
    name = "tensorrt"
    spend_cap_usd = tensorrt.get("spend_cap_usd", 0)
    if not _is_number(spend_cap_usd) or float(spend_cap_usd) < 0:
        raise ConfigError(
            f"{name}.spend_cap_usd must be a number >= 0, got {spend_cap_usd!r}"
        )
    host = _non_empty_str(tensorrt, name, "host", "colab_free")
    if host != "colab_free":
        raise ConfigError(
            f"{name}.host must be 'colab_free' while the spending cap is the "
            f"free Colab GPU, got {host!r}"
        )
    if float(spend_cap_usd) != 0:
        raise ConfigError(
            f"{name}.spend_cap_usd must be 0 for free Colab, got {spend_cap_usd!r}"
        )
    max_batch = _positive_int(tensorrt, name, "max_batch", default=8)
    batch_sizes = tensorrt.get("batch_sizes", [1, 2, 4, 8])
    if (
        not isinstance(batch_sizes, list)
        or not batch_sizes
        or not all(_is_positive_int(size) for size in batch_sizes)
    ):
        raise ConfigError(f"{name}.batch_sizes must be a list of integers >= 1")
    sizes = tuple(int(size) for size in batch_sizes)
    if max(sizes) > max_batch:
        raise ConfigError(
            f"{name}.batch_sizes cannot exceed {name}.max_batch {max_batch}"
        )
    partial_batch = _non_empty_str(tensorrt, name, "partial_batch", "run")
    if partial_batch not in {"run", "pad", "hold"}:
        raise ConfigError(
            f"{name}.partial_batch must be 'run', 'pad' or 'hold', "
            f"got {partial_batch!r}"
        )
    phase3_map50 = tensorrt.get("phase3_map50", 0.3423)
    if not _is_number(phase3_map50) or not 0 <= float(phase3_map50) <= 1:
        raise ConfigError(
            f"{name}.phase3_map50 must be from 0 to 1, got {phase3_map50!r}"
        )
    warmup = tensorrt.get("warmup", 10)
    if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
        raise ConfigError(f"{name}.warmup must be an integer >= 0, got {warmup!r}")
    return TensorRTConfig(
        spend_cap_usd=float(spend_cap_usd),
        host=host,
        weights=_required_path(tensorrt, name, "weights"),
        engine=_required_path(tensorrt, name, "engine"),
        imgsz=_positive_int(tensorrt, name, "imgsz", default=640),
        max_batch=max_batch,
        batch_sizes=sizes,
        warmup=warmup,
        frames=_positive_int(tensorrt, name, "frames", default=200),
        partial_batch=partial_batch,
        report_path=_required_path(tensorrt, name, "report_path"),
        eval_report_json=_required_path(tensorrt, name, "eval_report_json"),
        eval_report_md=_required_path(tensorrt, name, "eval_report_md"),
        phase3_map50=float(phase3_map50),
        pack_dir=_required_path(tensorrt, name, "pack_dir"),
    )


def _parse_backends(backends: dict[str, Any]) -> BackendsConfig:
    name = "backends"
    spend_cap_usd = backends.get("spend_cap_usd", 0)
    if not _is_number(spend_cap_usd) or float(spend_cap_usd) < 0:
        raise ConfigError(
            f"{name}.spend_cap_usd must be a number >= 0, got {spend_cap_usd!r}"
        )
    host = _non_empty_str(backends, name, "host", "colab_free")
    if host != "colab_free":
        raise ConfigError(f"{name}.host must be 'colab_free', got {host!r}")
    return BackendsConfig(
        spend_cap_usd=float(spend_cap_usd),
        host=host,
        pack_dir=_required_path(backends, name, "pack_dir"),
        report_path=_required_path(backends, name, "report_path"),
    )


def _parse_load_test(load_test: dict[str, Any]) -> LoadTestConfig:
    name = "load_test"
    spend_cap_usd = load_test.get("spend_cap_usd", 0)
    if not _is_number(spend_cap_usd) or float(spend_cap_usd) != 0:
        raise ConfigError(
            f"{name}.spend_cap_usd must be 0, got {spend_cap_usd!r}"
        )
    host = _non_empty_str(load_test, name, "host", "colab_free")
    if host != "colab_free":
        raise ConfigError(f"{name}.host must be 'colab_free', got {host!r}")
    feed_counts = load_test.get("feed_counts", [10, 25, 50, 100])
    if (
        not isinstance(feed_counts, list)
        or not feed_counts
        or not all(_is_positive_int(count) for count in feed_counts)
    ):
        raise ConfigError(
            f"{name}.feed_counts must be a list of integers >= 1, got {feed_counts!r}"
        )
    counts = tuple(int(count) for count in feed_counts)
    if list(counts) != sorted(counts) or len(set(counts)) != len(counts):
        raise ConfigError(
            f"{name}.feed_counts must be unique and increasing, got {feed_counts!r}"
        )
    camera_prefix = _non_empty_str(load_test, name, "camera_prefix", "cam")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", camera_prefix):
        raise ConfigError(
            "load_test.camera_prefix may use only letters, digits, - and _, "
            f"got {camera_prefix!r}"
        )
    partial_batch = _non_empty_str(load_test, name, "partial_batch", "run")
    if partial_batch not in {"run", "pad", "hold"}:
        raise ConfigError(
            f"{name}.partial_batch must be 'run', 'pad' or 'hold', "
            f"got {partial_batch!r}"
        )
    start_workers = _positive_int(load_test, name, "start_workers", default=1)
    max_workers = _positive_int(load_test, name, "max_workers", default=2)
    if max_workers < start_workers:
        raise ConfigError(
            f"{name}.max_workers must be >= {name}.start_workers, "
            f"got {max_workers} < {start_workers}"
        )
    gpu_idle_percent = _positive_float(load_test, name, "gpu_idle_percent", 70.0)
    if gpu_idle_percent > 100:
        raise ConfigError(
            f"{name}.gpu_idle_percent must be <= 100, got {gpu_idle_percent!r}"
        )
    max_drop_ratio = _unit_interval(load_test, name, "max_drop_ratio", 0.5)
    min_fps_ratio = _positive_float(load_test, name, "min_fps_ratio", 0.5)
    if min_fps_ratio > 1:
        raise ConfigError(f"{name}.min_fps_ratio must be <= 1, got {min_fps_ratio!r}")
    return LoadTestConfig(
        spend_cap_usd=float(spend_cap_usd),
        host=host,
        feed_counts=counts,
        queue_size=_positive_int(load_test, name, "queue_size", default=2),
        run_seconds=_positive_float(load_test, name, "run_seconds", 30.0),
        sample_seconds=_positive_float(load_test, name, "sample_seconds", 1.0),
        camera_prefix=camera_prefix,
        max_batch=_positive_int(load_test, name, "max_batch", default=8),
        partial_batch=partial_batch,
        weights=_required_path(load_test, name, "weights"),
        engine=_required_path(load_test, name, "engine"),
        imgsz=_positive_int(load_test, name, "imgsz", default=640),
        start_workers=start_workers,
        max_workers=max_workers,
        gpu_idle_percent=gpu_idle_percent,
        max_p95_lag_s=_positive_float(load_test, name, "max_p95_lag_s", 2.0),
        max_drop_ratio=max_drop_ratio,
        min_fps_ratio=min_fps_ratio,
        output_dir=_required_path(load_test, name, "output_dir"),
        report_path=_required_path(load_test, name, "report_path"),
        pack_dir=_required_path(load_test, name, "pack_dir"),
    )


def _parse_privacy(privacy: dict[str, Any]) -> PrivacyConfig:
    name = "privacy"
    face_confidence = _fraction(privacy, name, "face_confidence", 0.6)
    face_nms = _fraction(privacy, name, "face_nms", 0.3)
    plate_confidence = _fraction(privacy, name, "plate_confidence", 0.25)
    box_expand = _positive_float(privacy, name, "box_expand", 1.2)
    if box_expand < 1:
        raise ConfigError(f"{name}.box_expand must be >= 1, got {box_expand!r}")
    blur_kernel = _positive_int(privacy, name, "blur_kernel", default=31)
    if blur_kernel < 3 or blur_kernel % 2 == 0:
        raise ConfigError(
            f"{name}.blur_kernel must be an odd integer >= 3, got {blur_kernel!r}"
        )
    healthy_drop_ratio = _unit_interval(privacy, name, "healthy_drop_ratio", 0.5)
    if healthy_drop_ratio <= 0:
        raise ConfigError(
            f"{name}.healthy_drop_ratio must be > 0, got {healthy_drop_ratio!r}"
        )
    return PrivacyConfig(
        demo_seconds=_positive_float(privacy, name, "demo_seconds", 120.0),
        face_weights=_required_path(privacy, name, "face_weights"),
        plate_weights=_required_path(privacy, name, "plate_weights"),
        plate_class=_non_empty_str(privacy, name, "plate_class", "license_plate"),
        face_confidence=face_confidence,
        face_nms=face_nms,
        face_top_k=_positive_int(privacy, name, "face_top_k", default=5000),
        plate_confidence=plate_confidence,
        plate_max_area_fraction=_fraction(
            privacy, name, "plate_max_area_fraction", 0.03
        ),
        imgsz=_positive_int(privacy, name, "imgsz", default=640),
        device=_non_empty_str(privacy, name, "device", "cpu"),
        box_expand=box_expand,
        blur_kernel=blur_kernel,
        annotated_video=_required_path(privacy, name, "annotated_video"),
        jsonl_path=_required_path(privacy, name, "jsonl_path"),
        evidence_dir=_required_path(privacy, name, "evidence_dir"),
        topdown_image=_required_path(privacy, name, "topdown_image"),
        output_video=_required_path(privacy, name, "output_video"),
        report_path=_required_path(privacy, name, "report_path"),
        charts_dir=_required_path(privacy, name, "charts_dir"),
        profile_report=_required_path(privacy, name, "profile_report"),
        tensorrt_report=_required_path(privacy, name, "tensorrt_report"),
        load_test_report=_required_path(privacy, name, "load_test_report"),
        healthy_drop_ratio=healthy_drop_ratio,
        feeds_for_cost=_positive_int(privacy, name, "feeds_for_cost", default=100),
    )


def _parse_soak(soak: dict[str, Any]) -> SoakConfig:
    name = "soak"
    duration_seconds = _positive_float(soak, name, "duration_seconds", 3600.0)
    warmup_seconds = _non_negative_float(soak, name, "warmup_seconds", 300.0)
    compare_window_seconds = _positive_float(
        soak, name, "compare_window_seconds", 600.0
    )
    if warmup_seconds + 2 * compare_window_seconds > duration_seconds:
        raise ConfigError(
            "soak.duration_seconds must cover warmup plus two compare windows, "
            f"got duration {duration_seconds}, warmup {warmup_seconds}, "
            f"window {compare_window_seconds}"
        )
    max_rss_rise_percent = _positive_float(soak, name, "max_rss_rise_percent", 10.0)
    if max_rss_rise_percent > 100:
        raise ConfigError(
            f"soak.max_rss_rise_percent must be <= 100, got {max_rss_rise_percent!r}"
        )
    return SoakConfig(
        duration_seconds=duration_seconds,
        sample_seconds=_positive_float(soak, name, "sample_seconds", 10.0),
        warmup_seconds=warmup_seconds,
        compare_window_seconds=compare_window_seconds,
        max_rss_rise_mb=_positive_float(soak, name, "max_rss_rise_mb", 80.0),
        max_rss_rise_percent=max_rss_rise_percent,
        report_path=_required_path(soak, name, "report_path"),
        samples_path=_required_path(soak, name, "samples_path"),
    )


def _non_empty_str(section: dict[str, Any], name: str, key: str, default: str) -> str:
    value = section.get(key, default)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name}.{key} must be a non-empty string")
    return value


def _check_unit_point(value: Any, label: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(_is_number(item) and 0 <= item <= 1 for item in value)
    ):
        raise ConfigError(
            f"{label} must be [x, y] with each value from 0 to 1, got {value!r}"
        )
    return float(value[0]), float(value[1])


def _check_xy_point(value: Any, label: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(_is_number(item) and math.isfinite(float(item)) for item in value)
    ):
        raise ConfigError(f"{label} must be [x, y] with finite numbers, got {value!r}")
    return float(value[0]), float(value[1])


def _parse_debug(debug: dict[str, Any]) -> DebugConfig:
    return DebugConfig(
        detections_dir=_required_path(debug, "debug", "detections_dir"),
        sample_frames=_positive_int(debug, "debug", "sample_frames", default=10),
        tracking_video=_required_path(debug, "debug", "tracking_video"),
        tracking_max_seconds=(
            None
            if debug.get("tracking_max_seconds") is None
            else _positive_float(debug, "debug", "tracking_max_seconds", 0.0)
        ),
    )


def _parse_benchmark(benchmark: dict[str, Any]) -> BenchmarkConfig:
    models = benchmark.get("models")
    if (
        not isinstance(models, list)
        or len(models) < 2
        or not all(isinstance(model, str) and model for model in models)
    ):
        raise ConfigError("benchmark.models must list at least two model paths")

    match_iou = benchmark.get("match_iou", 0.5)
    if (
        not isinstance(match_iou, int | float)
        or isinstance(match_iou, bool)
        or not 0 < match_iou <= 1
    ):
        raise ConfigError(
            f"benchmark.match_iou must be in (0, 1], got {match_iou!r}"
        )

    return BenchmarkConfig(
        models=tuple(Path(model) for model in models),
        frames=_positive_int(benchmark, "benchmark", "frames", default=200),
        warmup=_positive_int(benchmark, "benchmark", "warmup", default=10),
        match_iou=float(match_iou),
    )


def _required_path(section: dict[str, Any], name: str, key: str) -> Path:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name}.{key} is required")
    return Path(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _fraction(section: dict[str, Any], name: str, key: str, default: float) -> float:
    value = section.get(key, default)
    if not _is_number(value) or not 0 < value < 1:
        raise ConfigError(f"{name}.{key} must be between 0 and 1, got {value!r}")
    return float(value)


def _unit_interval(
    section: dict[str, Any], name: str, key: str, default: float
) -> float:
    value = section.get(key, default)
    if not _is_number(value) or not 0 <= value <= 1:
        raise ConfigError(f"{name}.{key} must be from 0 to 1, got {value!r}")
    return float(value)


def _positive_float(
    section: dict[str, Any], name: str, key: str, default: float
) -> float:
    value = section.get(key, default)
    if not _is_number(value) or value <= 0:
        raise ConfigError(f"{name}.{key} must be a number > 0, got {value!r}")
    return float(value)


def _non_negative_float(
    section: dict[str, Any], name: str, key: str, default: float
) -> float:
    value = section.get(key, default)
    if not _is_number(value) or value < 0:
        raise ConfigError(f"{name}.{key} must be a number >= 0, got {value!r}")
    return float(value)


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _positive_int(section: dict[str, Any], name: str, key: str, default: int) -> int:
    value = section.get(key, default)
    if not _is_positive_int(value):
        raise ConfigError(f"{name}.{key} must be an integer >= 1, got {value!r}")
    return value


def _optional_positive_int(section: dict[str, Any], name: str, key: str) -> int | None:
    value = section.get(key)
    if value is None:
        return None
    if not _is_positive_int(value):
        raise ConfigError(
            f"{name}.{key} must be a positive integer or null, got {value!r}"
        )
    return value
