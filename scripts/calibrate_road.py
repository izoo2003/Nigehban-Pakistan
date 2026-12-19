"""Calibrate 4 road-plane points -> real-world meters, or verify an existing calibration."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.analytics.homography import (
    DistanceCheck,
    Homography,
    draw_calibration_overlay,
)
from traffic.analytics.line import Point, to_pixels
from traffic.config import PipelineConfig, load_config
from traffic.ingest.video_reader import read_frames

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument(
        "--frame",
        default=0,
        type=int,
        help="Kept-frame offset to sample from the video (default: 0).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate the calibration in YAML and save the overlay image without opening a GUI.",
    )
    parser.add_argument(
        "--tolerance-pct",
        default=10.0,
        type=float,
        help="Maximum allowed percentage error for the known-distance reference check.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Write newly clicked calibration points back into the YAML config.",
    )
    return parser.parse_args()


def sample_frame(config: PipelineConfig, offset: int) -> NDArray[np.uint8]:
    """Read one resized frame from the configured video without loading the whole clip."""
    if offset < 0:
        raise ValueError(f"--frame must be >= 0, got {offset}")
    for index, frame in enumerate(
        read_frames(
            config.video.path,
            stride=config.video.stride,
            resize_width=config.video.resize_width,
            max_frames=offset + 1,
        )
    ):
        if index == offset:
            return frame.image
    raise RuntimeError(f"Video ended before kept-frame offset {offset}")


def verify_calibration(
    config: PipelineConfig,
    image: NDArray[np.uint8],
    tolerance_pct: float,
) -> DistanceCheck | None:
    height, width = image.shape[:2]
    cal = config.calibration
    homography = Homography.from_normalized(
        cal.image_points, cal.world_points_m, width, height
    )
    ref_segment: tuple[Point, Point] | None = None
    check: DistanceCheck | None = None
    if cal.reference_check is not None:
        r1 = to_pixels(cal.reference_check.start, width, height)
        r2 = to_pixels(cal.reference_check.end, width, height)
        ref_segment = (r1, r2)
        check = homography.verify_distance(r1, r2, cal.reference_check.expected_meters)
        logger.info(
            "Reference distance check: measured %.2f m vs expected %.2f m "
            "(abs %.2f m, rel %.2f%%, tolerance %.1f%%) -> %s",
            check.measured_m,
            check.expected_m,
            check.abs_error_m,
            check.rel_error_pct,
            tolerance_pct,
            "PASS" if check.within_tolerance(tolerance_pct) else "FAIL",
        )
    else:
        logger.info("No calibration.reference_check configured; skipping distance check")

    overlay = draw_calibration_overlay(image, homography, ref_segment, check)
    cal.debug_image.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cal.debug_image), overlay)
    logger.info("Saved calibration overlay -> %s", cal.debug_image)
    return check


def click_points(
    image: NDArray[np.uint8], window_name: str, count: int, prompt: str
) -> list[Point]:
    """Open an OpenCV window to collect `count` clicked pixel points."""
    clicked: list[Point] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < count:
            clicked.append((float(x), float(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    logger.info("%s (u=undo, r=reset, Enter/s=confirm, q=quit)", prompt)

    try:
        while True:
            canvas = image.copy()
            for idx, pt in enumerate(clicked, start=1):
                center = (round(pt[0]), round(pt[1]))
                cv2.circle(canvas, center, 6, (0, 255, 0), -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"P{idx}",
                    (center[0] + 8, center[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            if len(clicked) >= 2:
                pts = np.array(
                    [(round(x), round(y)) for x, y in clicked], dtype=np.int32
                ).reshape((-1, 1, 2))
                cv2.polylines(
                    canvas, [pts], len(clicked) == count, (0, 255, 255), 2, cv2.LINE_AA
                )
            status = f"Clicked {len(clicked)}/{count} | u:undo r:reset Enter:done q:quit"
            cv2.putText(
                canvas,
                status,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                status,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("u") and clicked:
                clicked.pop()
            elif key == ord("r"):
                clicked.clear()
            elif key in (13, 10, ord("s")) and len(clicked) == count:
                return clicked
            elif key == ord("q"):
                raise SystemExit("Calibration cancelled by user.")
    finally:
        cv2.destroyWindow(window_name)


def prompt_world_rectangle() -> list[Point]:
    """Prompt for real-world rectangle size (width along road, depth across lanes)."""
    width_m = float(input("Enter road rectangle length along X (meters, e.g. 6.0): ").strip())
    depth_m = float(input("Enter road rectangle width across Y (meters, e.g. 7.0): ").strip())
    if width_m <= 0 or depth_m <= 0:
        raise ValueError("Road rectangle dimensions must be positive numbers.")
    return [(0.0, 0.0), (width_m, 0.0), (width_m, depth_m), (0.0, depth_m)]


def save_calibration_yaml(
    config_path: Path,
    norm_points: list[list[float]],
    world_points: list[list[float]],
    ref_check: dict[str, Any] | None,
) -> None:
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    cal = raw.setdefault("calibration", {})
    cal["image_points"] = norm_points
    cal["world_points_m"] = world_points
    if ref_check is not None:
        cal["reference_check"] = ref_check
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False)
    logger.info("Updated calibration section in %s", config_path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    image = sample_frame(config, args.frame)
    height, width = image.shape[:2]

    if args.verify_only:
        check = verify_calibration(config, image, args.tolerance_pct)
        if check is not None and not check.within_tolerance(args.tolerance_pct):
            raise SystemExit(
                f"Reference check failed: {check.rel_error_pct:.2f}% > {args.tolerance_pct:.1f}%"
            )
        return

    clicked = click_points(
        image,
        "Road Calibration - Click 4 Corners",
        4,
        "Click 4 road corners in order: far-left, far-right, near-right, near-left",
    )
    world_points = prompt_world_rectangle()
    homography = Homography(clicked, world_points)

    norm_points = [[round(x / width, 4), round(y / height, 4)] for x, y in clicked]
    world_list = [[round(x, 3), round(y, 3)] for x, y in world_points]

    ref_segment: tuple[Point, Point] | None = None
    check: DistanceCheck | None = None
    ref_yaml: dict[str, Any] | None = None

    verify_answer = input("Click 2 points to verify a known distance? [y/N]: ").strip().lower()
    if verify_answer == "y":
        ref_pts = click_points(
            image,
            "Reference Distance Check - Click 2 Points",
            2,
            "Click the two endpoints of a known distance on the road plane",
        )
        expected_m = float(input("Enter expected real-world distance (meters): ").strip())
        ref_segment = (ref_pts[0], ref_pts[1])
        check = homography.verify_distance(ref_pts[0], ref_pts[1], expected_m)
        logger.info(
            "Measured %.2f m vs %.2f m (%.2f%% error)",
            check.measured_m,
            check.expected_m,
            check.rel_error_pct,
        )
        ref_yaml = {
            "start": [round(ref_pts[0][0] / width, 4), round(ref_pts[0][1] / height, 4)],
            "end": [round(ref_pts[1][0] / width, 4), round(ref_pts[1][1] / height, 4)],
            "expected_meters": round(expected_m, 3),
        }

    overlay = draw_calibration_overlay(image, homography, ref_segment, check)
    config.calibration.debug_image.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(config.calibration.debug_image), overlay)
    logger.info("Saved calibration overlay -> %s", config.calibration.debug_image)

    snippet: dict[str, Any] = {
        "calibration": {
            "image_points": norm_points,
            "world_points_m": world_list,
        }
    }
    if ref_yaml is not None:
        snippet["calibration"]["reference_check"] = ref_yaml
    logger.info("YAML calibration snippet:\n%s", yaml.safe_dump(snippet, sort_keys=False))

    if args.save:
        save_calibration_yaml(args.config, norm_points, world_list, ref_yaml)


if __name__ == "__main__":
    main()
