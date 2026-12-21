"""Per-track speed estimation tests, with no model and no video."""

from __future__ import annotations

import pytest

from traffic.analytics.speed import SpeedEstimator


def _simulate_constant_velocity(
    speed_kmh: float,
    stride: int,
    source_fps: float = 30.0,
    duration_s: float = 2.0,
    time_scale: float = 1.0,
) -> list[float]:
    """Feed a synthetic track moving at `speed_kmh` along +X at a given frame stride."""
    estimator = SpeedEstimator(
        window_seconds=0.6,
        min_samples=3,
        min_displacement_m=0.3,
        max_plausible_kmh=140.0,
        smoothing_alpha=1.0,  # unsmoothed to verify exact velocity formula
        time_scale=time_scale,
    )
    speed_mps = speed_kmh / 3.6
    readings: list[float] = []
    total_frames = int(duration_s * source_fps)
    for frame_idx in range(0, total_frames + 1, stride):
        t = frame_idx / source_fps
        # Positions advance on the video clock; time_scale converts that to real time.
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


def test_time_scale_converts_video_clock_speed_to_real_kmh() -> None:
    # 36 km/h on the video clock is 36/1.30 km/h after a 1.30x sped-up clip.
    readings = _simulate_constant_velocity(36.0, stride=1, time_scale=1.30)
    assert readings, "expected speed readings after the window fills"
    for value in readings:
        assert value == pytest.approx(36.0 / 1.30, rel=1e-3)


def test_no_reading_until_the_speed_window_is_full() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.4,
        min_samples=3,
        min_displacement_m=0.1,
        smoothing_alpha=1.0,
    )
    # Stride-2 style samples every 1/15 s: three samples span only ~0.13 s.
    early: list[float] = []
    for i in range(3):
        t = i / 15.0
        out = estimator.update({1: (10.0 * t, 0.0)}, t)
        early.extend(reading.speed_kmh for reading in out.values())
    assert early == []

    filled = None
    for i in range(3, 8):
        t = i / 15.0
        out = estimator.update({1: (10.0 * t, 0.0)}, t)
        if 1 in out:
            filled = out[1]
            break
    assert filled is not None
    assert filled.dt_s == pytest.approx(0.4, abs=1e-6)
    assert filled.speed_kmh == pytest.approx(36.0, rel=1e-3)


def test_drop_track_clears_history_so_reentry_waits_for_a_full_window() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.4,
        min_samples=3,
        min_displacement_m=0.1,
        smoothing_alpha=1.0,
    )
    for i in range(8):
        t = i / 15.0
        estimator.update({1: (10.0 * t, 0.0)}, t)
    assert estimator.track_median_kmh(1) is not None

    estimator.drop_track(1)
    assert estimator.track_median_kmh(1) is None
    out = estimator.update({1: (10.0, 0.0)}, 8 / 15.0)
    assert out == {}


def test_stationary_jittering_vehicle_reports_zero_kmh() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.8,
        min_samples=3,
        min_displacement_m=0.5,
        smoothing_alpha=0.5,
    )
    jitter = [
        (3.0, 2.0),
        (3.08, 2.04),
        (2.96, 1.98),
        (3.05, 2.02),
        (3.01, 1.99),
        (3.04, 2.01),
    ]
    reported = False
    for idx, pt in enumerate(jitter):
        out = estimator.update({7: pt}, idx * 0.2)
        if 7 in out:
            reported = True
            assert out[7].speed_kmh == 0.0
    assert reported
    assert estimator.track_median_kmh(7) == 0.0


def test_implausible_teleport_spike_is_rejected() -> None:
    estimator = SpeedEstimator(
        window_seconds=0.5,
        min_samples=3,
        min_displacement_m=0.2,
        max_plausible_kmh=120.0,
        smoothing_alpha=0.5,
    )
    # 10 m/s = 36 km/h until the 0.5 s window is full.
    for i in range(6):
        estimator.update({1: (i * 1.0, 0.0)}, i * 0.1)
    before = estimator.track_median_kmh(1)
    assert before == pytest.approx(36.0, abs=0.5)

    # Sudden 50 m jump in 0.1 s (~1800 km/h): must be rejected without corrupting smoothed speed.
    out = estimator.update({1: (55.0, 0.0)}, 0.6)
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
        {"time_scale": 0.0},
        {"time_scale": -1.3},
    ],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SpeedEstimator(**kwargs)  # type: ignore[arg-type]
