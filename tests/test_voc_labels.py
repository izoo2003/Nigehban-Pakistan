"""VOC conversion tests that do not need a model, video, or real XML set."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.detection.metrics import load_yolo_labels
from traffic.detection.voc_labels import (
    VocBox,
    convert_voc_boxes,
    parse_voc_xml,
    scale_xyxy,
    xyxy_to_yolo,
    yolo_lines,
)

CLASSES = ("car", "motorcycle", "bus", "truck", "rickshaw", "qingqi")
CLASS_MAP = {
    "car": "car",
    "motorcycles": "motorcycle",
    "rickshaw": "rickshaw",
}


def _write_xml(path: Path) -> None:
    path.write_text(
        """<annotation>
  <size><width>1280</width><height>720</height></size>
  <object>
    <name>car</name>
    <bndbox><xmin>128</xmin><ymin>72</ymin><xmax>256</xmax><ymax>216</ymax></bndbox>
  </object>
  <object>
    <name>motorcycles</name>
    <bndbox><xmin>640</xmin><ymin>360</ymin><xmax>768</xmax><ymax>504</ymax></bndbox>
  </object>
  <object>
    <name>person</name>
    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>40</xmax><ymax>80</ymax></bndbox>
  </object>
  <object>
    <name>heavytraffic</name>
    <bndbox><xmin>800</xmin><ymin>200</ymin><xmax>980</xmax><ymax>400</ymax></bndbox>
  </object>
  <object>
    <name>rickshaw</name>
    <bndbox><xmin>300</xmin><ymin>300</ymin><xmax>420</xmax><ymax>450</ymax></bndbox>
  </object>
</annotation>
""",
        encoding="utf-8",
    )


def test_parse_and_scale_voc_box(tmp_path: Path) -> None:
    xml_path = tmp_path / "16778.xml"
    _write_xml(xml_path)
    width, height, boxes = parse_voc_xml(xml_path)
    assert (width, height) == (1280, 720)
    assert len(boxes) == 5

    scaled = scale_xyxy(boxes[0], target_width=960, target_height=540)
    assert scaled == pytest.approx((96.0, 54.0, 192.0, 162.0))


def test_convert_maps_usable_classes_and_flags_review() -> None:
    boxes = [
        VocBox("car", 128, 72, 256, 216, 1280, 720),
        VocBox("motorcycles", 640, 360, 768, 504, 1280, 720),
        VocBox("person", 10, 10, 40, 80, 1280, 720),
        VocBox("heavytraffic", 800, 200, 980, 400, 1280, 720),
        VocBox("rickshaw", 300, 300, 420, 450, 1280, 720),
    ]
    result = convert_voc_boxes(
        boxes,
        CLASSES,
        CLASS_MAP,
        drop_classes=("person",),
        review_classes=("heavytraffic",),
        target_width=960,
        target_height=540,
    )
    assert [box.class_name for box in result.boxes] == ["car", "motorcycle", "rickshaw"]
    assert [box.source_name for box in result.dropped] == ["person"]
    assert [box.source_name for box in result.review] == ["heavytraffic"]


def test_yolo_round_trip_matches_metrics_loader(tmp_path: Path) -> None:
    mapped = convert_voc_boxes(
        [VocBox("car", 128, 72, 256, 216, 1280, 720)],
        CLASSES,
        CLASS_MAP,
        drop_classes=(),
        review_classes=(),
        target_width=960,
        target_height=540,
    ).boxes
    label_path = tmp_path / "frame.txt"
    label_path.write_text("\n".join(yolo_lines(mapped, 960, 540)) + "\n", encoding="utf-8")

    loaded = load_yolo_labels(label_path, 960, 540, CLASSES)
    assert len(loaded) == 1
    assert loaded[0].class_name == "car"
    assert loaded[0].xyxy == pytest.approx((96.0, 54.0, 192.0, 162.0), abs=0.05)


def test_xyxy_to_yolo_rejects_empty_box() -> None:
    with pytest.raises(ValueError, match="positive box"):
        xyxy_to_yolo((10.0, 10.0, 10.0, 20.0), 100, 100)
