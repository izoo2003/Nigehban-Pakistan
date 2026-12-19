"""Load pipeline settings from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a config file is missing a value or has an invalid one."""


@dataclass(frozen=True)
class VideoConfig:
    path: Path
    stride: int
    resize_width: int | None
    max_frames: int | None


@dataclass(frozen=True)
class DetectionConfig:
    weights: Path
    classes: tuple[str, ...]
    confidence: float
    imgsz: int
    device: str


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
class PipelineConfig:
    video: VideoConfig
    detection: DetectionConfig
    tracking: TrackingConfig
    counting: CountingConfig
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
    return PipelineConfig(
        video=_parse_video(_section(raw, "video")),
        detection=detection,
        tracking=tracking,
        counting=_parse_counting(_section(raw, "counting")),
        debug=_parse_debug(_section(raw, "debug")),
        benchmark=_parse_benchmark(_section(raw, "benchmark")),
    )


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Config needs a '{name}' section")
    return section


def _parse_video(video: dict[str, Any]) -> VideoConfig:
    return VideoConfig(
        path=_required_path(video, "video", "path"),
        stride=_positive_int(video, "video", "stride", default=1),
        resize_width=_optional_positive_int(video, "video", "resize_width"),
        max_frames=_optional_positive_int(video, "video", "max_frames"),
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
