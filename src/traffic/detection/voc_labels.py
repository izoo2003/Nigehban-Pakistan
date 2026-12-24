"""Convert Pascal VOC boxes into YOLO labels for the Phase 3 class list."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VocBox:
    source_name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    image_width: int
    image_height: int


@dataclass(frozen=True)
class MappedBox:
    class_id: int
    class_name: str
    source_name: str
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class ConversionResult:
    boxes: tuple[MappedBox, ...]
    dropped: tuple[VocBox, ...]
    review: tuple[VocBox, ...]


def parse_voc_xml(path: Path) -> tuple[int, int, list[VocBox]]:
    """Read image size and object boxes from one VOC XML file."""
    if not path.is_file():
        raise FileNotFoundError(f"VOC XML not found: {path}")

    root = ET.parse(path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{path} is missing a <size> block")
    width = int(size.findtext("width") or "0")
    height = int(size.findtext("height") or "0")
    if width < 1 or height < 1:
        raise ValueError(f"{path} has invalid size {width}x{height}")

    boxes: list[VocBox] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if not name or bnd is None:
            raise ValueError(f"{path} has an object without a name or bndbox")
        boxes.append(
            VocBox(
                source_name=name,
                xmin=float(bnd.findtext("xmin") or "0"),
                ymin=float(bnd.findtext("ymin") or "0"),
                xmax=float(bnd.findtext("xmax") or "0"),
                ymax=float(bnd.findtext("ymax") or "0"),
                image_width=width,
                image_height=height,
            )
        )
    return width, height, boxes


def scale_xyxy(
    box: VocBox, target_width: int, target_height: int
) -> tuple[float, float, float, float]:
    """Scale a VOC box onto the extracted test-image size and clamp it."""
    if target_width < 1 or target_height < 1:
        raise ValueError(
            f"Target size must be >= 1, got {target_width}x{target_height}"
        )
    scale_x = target_width / box.image_width
    scale_y = target_height / box.image_height
    x1 = max(0.0, min(float(target_width), box.xmin * scale_x))
    y1 = max(0.0, min(float(target_height), box.ymin * scale_y))
    x2 = max(0.0, min(float(target_width), box.xmax * scale_x))
    y2 = max(0.0, min(float(target_height), box.ymax * scale_y))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Scaled box is empty for {box.source_name}: {(x1, y1, x2, y2)}"
        )
    return (x1, y1, x2, y2)


def xyxy_to_yolo(
    xyxy: tuple[float, float, float, float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    """Convert pixel xyxy to normalized YOLO cx, cy, w, h."""
    x1, y1, x2, y2 = xyxy
    width = x2 - x1
    height = y2 - y1
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"YOLO conversion needs a positive box, got {xyxy}")
    cx = ((x1 + x2) / 2.0) / image_width
    cy = ((y1 + y2) / 2.0) / image_height
    return (cx, cy, width / image_width, height / image_height)


def convert_voc_boxes(
    boxes: Sequence[VocBox],
    class_names: Sequence[str],
    class_map: Mapping[str, str],
    drop_classes: Sequence[str],
    review_classes: Sequence[str],
    target_width: int,
    target_height: int,
) -> ConversionResult:
    """Map usable VOC boxes onto the canonical class list."""
    name_to_id = {name: index for index, name in enumerate(class_names)}
    drop = {name.strip() for name in drop_classes}
    review = {name.strip() for name in review_classes}

    mapped: list[MappedBox] = []
    dropped: list[VocBox] = []
    flagged: list[VocBox] = []
    for box in boxes:
        source = box.source_name
        if source in drop:
            dropped.append(box)
            continue
        if source in review or source not in class_map:
            flagged.append(box)
            continue
        canonical = class_map[source]
        if canonical not in name_to_id:
            raise ValueError(
                f"Mapped class {canonical!r} is not in the canonical list {list(class_names)}"
            )
        mapped.append(
            MappedBox(
                class_id=name_to_id[canonical],
                class_name=canonical,
                source_name=source,
                xyxy=scale_xyxy(box, target_width, target_height),
            )
        )
    return ConversionResult(tuple(mapped), tuple(dropped), tuple(flagged))


def yolo_lines(
    boxes: Sequence[MappedBox], image_width: int, image_height: int
) -> list[str]:
    """Format mapped boxes as YOLO label lines."""
    lines: list[str] = []
    for box in boxes:
        cx, cy, width, height = xyxy_to_yolo(box.xyxy, image_width, image_height)
        lines.append(
            f"{box.class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"
        )
    return lines


def box_area_frac(
    xyxy: tuple[float, float, float, float], image_width: int, image_height: int
) -> float:
    x1, y1, x2, y2 = xyxy
    image_area = float(image_width * image_height)
    if image_area <= 0.0:
        raise ValueError("Image area must be positive")
    return max(0.0, (x2 - x1) * (y2 - y1) / image_area)
