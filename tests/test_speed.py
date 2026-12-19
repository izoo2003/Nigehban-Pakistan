"""Per-track speed estimation tests, with no model and no video."""

from __future__ import annotations

import pytest

from traffic.analytics.speed import SpeedEstimator


def _simulate_constant_velocity(
    speed_kmh: float,
    stride: int,
    source_fps: float = 30.0,
    duration_s: float = 2.0,
) -> list[float]:
    """Feed a synthetic track moving at `speed_kmh` along +X at a given frame stride."""
    estimator = SpeedEstimator(
        window_seconds=0.6,
        min_samples=3,
        min_displacement_m=0.3,
        max_plausible_kmh=140.0,
        smoothing_alpha=1.0,  # unsmoothed to verify exact velocity formula
    )
    speed_mps = speed_kmh / 3.6
    readings: list[float] = []
    total_frames = int(duration_s * source_fps)
    for frame_idx in range(0, total_frames + 1, stride):
        t = frame_idx / source_fps
        x = speed_mps * t
        out = estimator.update({1: (x, 2.0)}, t)
        if 1 in out:
            readings.append(out[1].speed_kmh)
    return readings


@pytest.mark.parametrize("stride", [1, 2, 3, 5])
def test_constant_velocity_is_invariant_to_frame_stride(stride: int) -> None:
    readings = _simulate_constant_velocity(36.0, stride=stride)
    assert readings, "expected speed readings after warmup"
    for value in readings:
        assert value == pytest.approx(36.0, rel=1e-3)


def test_stationary_jittering_vehicle_reports_zero_kmh() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.8,
        min_samples=3,
        min_displacement_m=0.5,
        smoothing_alpha=0.5,
    )
    jitter = [(3.0, 2.0), (3.08, 2.04), (2.96, 1.98), (3.05, 2.02), (3.01, 1.99)]
    for idx, pt in enumerate(jitter):
        out = estimator.update({7: pt}, idx * 0.2)
        if 7 in out:
            assert out[7].speed_kmh == 0.0
    assert estimator.track_median_kmh(7) == 0.0


def test_implausible_teleport_spike_is_rejected() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.5,
        min_samples=3,
        min_displacement_m=0.2,
        max_plausible_kmh=120.0,
        smoothing_alpha=0.5,
    )
    # 10 m/s = 36 km/h for 4 frames
    for i in range(4):
        estimator.update({1: (i * 1.0, 0.0)}, i * 0.1)
    before = estimator.track_median_kmh(1)
    assert before == pytest.approx(36.0, abs=0.5)

    # Sudden 50 m jump in 0.1 s (~1800 km/h): must be rejected without corrupting smoothed speed.
    out = estimator.update({1: (53.0, 0.0)}, 0.4)
    assert 1 in out
    assert out[1].speed_kmh == pytest.approx(36.0, abs=0.5)


def test_ema_smoothing_damps_step_change() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.4,
        min_samples=3,
        min_displacement_m=0.1,
        smoothing_alpha=0.25,
    )
    # Start at 36 km/h (10 m/s), then jump to 72 km/h (20 m/s).
    positions = [
        (0.0, 0.0),
        (0.2, 2.0),
        (0.4, 4.0),  # 36 km/h
        (0.6, 8.0),  # window 0.2..0.6 -> 6m / 0.4s = 54 km/h
        (0.8, 12.0),  # window 0.4..0.8 -> 8m / 0.4s = 72 km/h
    ]
    speeds: list[float] = []
    for t, x in positions:
        out = estimator.update({1: (x, 0.0)}, t)
        if 1 in out:
            speeds.append(out[1].speed_kmh)
    assert speeds[0] == pytest.approx(36.0, abs=1e-3)
    assert 36.0 < speeds[-1] < 72.0


def test_duplicate_or_non_increasing_timestamps_are_ignored() -> None:
    estimator = SpeedEstimator(window_seconds=0.5, min_samples=2, min_displacement_m=0.0)
    estimator.update({1: (0.0, 0.0)}, 1.0)
    assert estimator.update({1: (10.0, 0.0)}, 1.0) == {}
    assert estimator.update({1: (10.0, 0.0)}, 0.5) == {}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_seconds": 0.0},
        {"min_samples": 1},
        {"min_displacement_m": -0.1},
        {"max_plausible_kmh": 0.0},
        {"smoothing_alpha": 0.0},
        {"smoothing_alpha": 1.2},
    ],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SpeedEstimator(**kwargs)  # type: ignore[arg-type]
