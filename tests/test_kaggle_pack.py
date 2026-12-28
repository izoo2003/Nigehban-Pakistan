"""Kaggle pack tests on tiny fake frames. No model, video, or real dashcam folder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from traffic.detection.kaggle_pack import (
    PackConfig,
    assert_no_forbidden_ids,
    build_kaggle_pack,
    dashcam_stem,
)

CLASSES = (
    "car",
    "motorcycle",
    "bus",
    "truck",
    "rickshaw",
    "qingqi",
    "van",
    "ambulance",
)


def _write_jpg(path: Path, width: int = 32, height: int = 18) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (40, 80, 120)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write fake image: {path}")


def _write_label(path: Path, class_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{class_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def _write_assignment(path: Path) -> None:
    path.write_text(
        "source_id,filename,split,lighting,sequence_id\n"
        "10,10.jpg,train,,\n"
        "11,11.jpg,train,,\n"
        "20,20.jpg,val,day,val_seq\n"
        "30,30.jpg,test_set,night,night_seq\n"
        "40,40.jpg,unused,night,buffer\n",
        encoding="utf-8",
    )


def _config(tmp_path: Path) -> PackConfig:
    dashcam = tmp_path / "dashcam"
    for source_id in (10, 11, 20, 30, 40):
        _write_jpg(dashcam / f"{source_id}.jpg")

    train_labels = tmp_path / "train_labels"
    val_labels = tmp_path / "val_labels"
    _write_label(train_labels / f"{dashcam_stem(10)}.txt", 0)
    _write_label(train_labels / f"{dashcam_stem(11)}.txt", 4)
    _write_label(train_labels / "new_traffic_day_f000000.txt", 5)
    _write_label(val_labels / f"{dashcam_stem(20)}.txt", 1)

    new_traffic = tmp_path / "new_traffic"
    _write_jpg(new_traffic / "new_traffic_day_f000000.jpg", width=16, height=9)

    assignment = tmp_path / "dashcam_split.csv"
    _write_assignment(assignment)
    return PackConfig(
        classes=CLASSES,
        assignment_csv=assignment,
        dashcam_dir=dashcam,
        train_labels_dir=train_labels,
        val_labels_dir=val_labels,
        new_traffic_images_dir=new_traffic,
        output_dir=tmp_path / "kaggle",
        target_width=16,
        target_height=9,
    )


def test_dashcam_stem_pads_source_id() -> None:
    assert dashcam_stem(15001) == "dashcam_f015001"


def test_pack_resizes_and_pairs_train_and_val(tmp_path: Path) -> None:
    config = _config(tmp_path)
    train_result, val_result = build_kaggle_pack(config)

    assert train_result.images == 3
    assert train_result.labels == 3
    assert train_result.boxes == 3
    assert train_result.class_counts == {"car": 1, "rickshaw": 1, "qingqi": 1}
    assert val_result.images == 1
    assert val_result.class_counts == {"motorcycle": 1}

    packed = cv2.imread(str(config.output_dir / "images" / "train" / "dashcam_f000010.jpg"))
    assert packed is not None
    assert packed.shape[1] == 16
    assert packed.shape[0] == 9

    names = {path.name for path in (config.output_dir / "images" / "train").glob("*.jpg")}
    assert "dashcam_f000030.jpg" not in names
    assert "dashcam_f000040.jpg" not in names
    assert not (config.output_dir / "images" / "test_set").exists()


def test_pack_writes_class_order(tmp_path: Path) -> None:
    config = _config(tmp_path)
    build_kaggle_pack(config)
    data = yaml.safe_load((config.output_dir / "data.yaml").read_text(encoding="utf-8"))
    assert "path" not in data
    assert data["train"] == "images/train"
    assert data["val"] == "images/val"
    assert list(data["names"].values()) == list(CLASSES)
    classes_txt = (config.output_dir / "classes.txt").read_text(encoding="utf-8").split()
    assert classes_txt == list(CLASSES)


def test_forbidden_ids_are_rejected() -> None:
    rows = [
        {"source_id": "10", "split": "train"},
        {"source_id": "30", "split": "test_set"},
    ]
    with pytest.raises(ValueError, match="held-out"):
        assert_no_forbidden_ids(rows, {10, 30})
