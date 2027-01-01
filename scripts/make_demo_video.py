"""Write a 2-minute annotated demo clip with faces and plates blurred."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import PipelineConfig, load_config
from traffic.privacy.blur import blur_boxes
from traffic.privacy.detect import FaceDetector, PlateDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    parser.add_argument(
        "--skip-analyze",
        action="store_true",
        help="Blur an existing annotated clip instead of running the pipeline.",
    )
    return parser.parse_args()


def resolve_config_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def write_demo_config(config_path: Path, config: PipelineConfig) -> Path:
    """Copy the live YAML and point the 2-minute run at isolated output paths."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Config must be a mapping: {config_path}")
    raw["event_bus"]["backend"] = "memory"
    raw["events"]["max_seconds"] = config.privacy.demo_seconds
    raw["events"]["jsonl_path"] = str(config.privacy.jsonl_path).replace("\\", "/")
    raw["events"]["evidence_dir"] = str(config.privacy.evidence_dir).replace("\\", "/")
    raw["events"]["output_video"] = str(config.privacy.annotated_video).replace("\\", "/")
    raw["events"]["topdown_image"] = str(config.privacy.topdown_image).replace("\\", "/")
    out = config.privacy.annotated_video.parent / "demo_pipeline.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return out


def run_analysis(demo_config: Path, seconds: float) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_video.py"),
        "--config",
        str(demo_config),
        "--seconds",
        str(seconds),
    ]
    logger.info("Running %s", " ".join(command))
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def blur_video(config: PipelineConfig) -> tuple[int, int, int, float]:
    privacy = config.privacy
    source = privacy.annotated_video
    if not source.is_file():
        raise FileNotFoundError(f"Annotated video not found: {source}")
    faces = FaceDetector(
        privacy.face_weights,
        privacy.face_confidence,
        privacy.face_nms,
        privacy.face_top_k,
    )
    plates = PlateDetector(
        privacy.plate_weights,
        privacy.plate_class,
        privacy.plate_confidence,
        privacy.imgsz,
        privacy.device,
        privacy.plate_max_area_fraction,
    )
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(f"Cannot open annotated video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 15.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    privacy.output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(privacy.output_video),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Cannot write {privacy.output_video}")
    frames = 0
    face_boxes = 0
    plate_boxes = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            face_hits = faces.detect(frame)
            plate_hits = plates.detect(frame)
            face_boxes += len(face_hits)
            plate_boxes += len(plate_hits)
            blurred = blur_boxes(
                frame,
                [*face_hits, *plate_hits],
                privacy.blur_kernel,
                privacy.box_expand,
            )
            writer.write(blurred)
            frames += 1
            if frames % 150 == 0:
                logger.info(
                    "Blurred %d frames, faces %d, plates %d",
                    frames,
                    face_boxes,
                    plate_boxes,
                )
    finally:
        capture.release()
        writer.release()
    elapsed = time.perf_counter() - started
    return frames, face_boxes, plate_boxes, elapsed


def write_report(
    path: Path,
    frames: int,
    face_boxes: int,
    plate_boxes: int,
    elapsed_s: float,
    demo_seconds: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 5.5 demo blur",
        "",
        f"- Demo seconds: {demo_seconds:.0f}",
        f"- Frames: {frames}",
        f"- Face boxes: {face_boxes}",
        f"- Plate boxes: {plate_boxes}",
        f"- Blur elapsed: {elapsed_s:.1f} s",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)


def main() -> None:
    args = parse_args()
    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    if not args.skip_analyze:
        demo_config = write_demo_config(config_path, config)
        run_analysis(demo_config, config.privacy.demo_seconds)
    frames, face_boxes, plate_boxes, elapsed = blur_video(config)
    write_report(
        config.privacy.report_path,
        frames,
        face_boxes,
        plate_boxes,
        elapsed,
        config.privacy.demo_seconds,
    )
    logger.info(
        "Published %s (%d frames, %d face boxes, %d plate boxes)",
        config.privacy.output_video,
        frames,
        face_boxes,
        plate_boxes,
    )


if __name__ == "__main__":
    main()
