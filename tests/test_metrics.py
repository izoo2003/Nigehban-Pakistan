"""Unit tests for Phase 3 pure-Python object detection metrics (no model/video)."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.detection.metrics import (
    BACKGROUND_LABEL,
    FAILURE_CLASS_MISMATCH,
    FAILURE_FALSE_POSITIVE,
    FAILURE_LOCALIZATION,
    FAILURE_MISS,
    GroundTruthBox,
    ImageEvalSample,
    PredictedBox,
    collect_failures,
    compute_ap,
    evaluate_dataset,
    format_markdown_report,
    load_yolo_labels,
    rank_failures,
    summary_to_dict,
    yolo_to_xyxy,
)

CLASSES = ("car", "motorcycle", "bus", "truck", "rickshaw", "qingqi")


def test_yolo_to_xyxy_converts_and_clamps() -> None:
    box = yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, image_width=1000, image_height=500)
    assert box == pytest.approx((400.0, 150.0, 600.0, 350.0))

    clamped = yolo_to_xyxy(0.05, 0.95, 0.2, 0.2, image_width=100, image_height=100)
    assert clamped == pytest.approx((0.0, 85.0, 15.0, 100.0))


def test_yolo_to_xyxy_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        yolo_to_xyxy(0.5, 0.5, 0.0, 0.2, 100, 100)
    with pytest.raises(ValueError):
        yolo_to_xyxy(0.5, 0.5, 0.2, 0.2, 0, 100)


def test_load_yolo_labels_parses_and_handles_empty(tmp_path: Path) -> None:
    label_file = tmp_path / "frame_001.txt"
    label_file.write_text("0 0.5 0.5 0.2 0.2\n4 0.25 0.75 0.1 0.2\n", encoding="utf-8")

    boxes = load_yolo_labels(label_file, image_width=100, image_height=200, class_names=CLASSES)
    assert len(boxes) == 2
    assert boxes[0].class_name == "car"
    assert boxes[0].xyxy == pytest.approx((40.0, 80.0, 60.0, 120.0))
    assert boxes[1].class_id == 4
    assert boxes[1].class_name == "rickshaw"

    empty_file = tmp_path / "bg.txt"
    empty_file.write_text("\n  \n", encoding="utf-8")
    assert load_yolo_labels(empty_file, 100, 100, CLASSES) == []


def test_load_yolo_labels_rejects_out_of_range_class(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of range"):
        load_yolo_labels(bad_file, 100, 100, CLASSES)


def test_load_yolo_labels_parses_van_and_ambulance_ids(tmp_path: Path) -> None:
    class_names = (*CLASSES, "van", "ambulance")
    label_file = tmp_path / "frame_008.txt"
    label_file.write_text("6 0.5 0.5 0.2 0.2\n7 0.25 0.75 0.1 0.2\n", encoding="utf-8")

    boxes = load_yolo_labels(
        label_file, image_width=100, image_height=200, class_names=class_names
    )
    assert [box.class_id for box in boxes] == [6, 7]
    assert [box.class_name for box in boxes] == ["van", "ambulance"]


def test_compute_ap_edge_cases() -> None:
    assert compute_ap([], []) == 0.0
    assert compute_ap([0.0], [0.0]) == 0.0
    assert compute_ap([1.0], [1.0]) == pytest.approx(1.0)
    # 1 FP then 1 TP on 1 GT -> recall=[0.0, 1.0], prec=[0.0, 0.5] -> AP = 0.5
    assert compute_ap([0.0, 1.0], [0.0, 0.5]) == pytest.approx(0.5)


def test_evaluate_dataset_perfect_predictions() -> None:
    samples = [
        ImageEvalSample(
            image_id="img1",
            lighting="day",
            ground_truth=(
                GroundTruthBox((10.0, 10.0, 50.0, 50.0), 0, "car"),
                GroundTruthBox((60.0, 20.0, 90.0, 80.0), 4, "rickshaw"),
            ),
            predictions=(
                PredictedBox((10.0, 10.0, 50.0, 50.0), 0.95, 0, "car"),
                PredictedBox((60.0, 20.0, 90.0, 80.0), 0.90, 4, "rickshaw"),
            ),
        )
    ]

    summary = evaluate_dataset(samples, CLASSES)
    assert summary.map50_present_classes == pytest.approx(1.0)
    assert summary.map50_95_present_classes == pytest.approx(1.0)
    by_name = {cm.class_name: cm for cm in summary.classes}
    assert by_name["car"].ap50 == pytest.approx(1.0)
    assert by_name["rickshaw"].ap50 == pytest.approx(1.0)
    assert by_name["car"].tp_at_conf == 1
    assert by_name["car"].fp_at_conf == 0
    assert by_name["car"].fn_at_conf == 0


def test_evaluate_dataset_penalizes_duplicate_and_high_conf_fp() -> None:
    # Single GT car; higher-confidence FP box far away + lower-confidence exact match.
    samples = [
        ImageEvalSample(
            image_id="img1",
            lighting="day",
            ground_truth=(GroundTruthBox((0.0, 0.0, 40.0, 40.0), 0, "car"),),
            predictions=(
                PredictedBox((200.0, 200.0, 240.0, 240.0), 0.99, 0, "car"),
                PredictedBox((0.0, 0.0, 40.0, 40.0), 0.80, 0, "car"),
                PredictedBox((0.0, 0.0, 40.0, 40.0), 0.70, 0, "car"),  # duplicate FP
            ),
        )
    ]

    summary = evaluate_dataset(samples, CLASSES)
    car = summary.classes[0]
    assert car.ap50 == pytest.approx(0.5)
    assert car.tp_at_conf == 1
    assert car.fp_at_conf == 2
    assert car.fn_at_conf == 0


def test_evaluate_dataset_multi_iou_thresholds() -> None:
    # Box overlap: GT [0,0,10,10] (area 100), Pred [0,0,10,6] -> inter=60, union=100 -> IoU=0.60.
    # Matches thresholds 0.50, 0.55, 0.60 (3 of 10 COCO thresholds) -> AP50=1.0, AP50:95=0.30.
    samples = [
        ImageEvalSample(
            image_id="img1",
            lighting="day",
            ground_truth=(GroundTruthBox((0.0, 0.0, 10.0, 10.0), 0, "car"),),
            predictions=(PredictedBox((0.0, 0.0, 10.0, 6.0), 0.90, 0, "car"),),
        )
    ]

    summary = evaluate_dataset(samples, CLASSES)
    car = summary.classes[0]
    assert car.ap50 == pytest.approx(1.0)
    assert car.ap50_95 == pytest.approx(0.30)


def test_evaluate_dataset_baseline_missing_classes_and_day_night_breakdown() -> None:
    # Simulates pretrained COCO model (knows car/motorcycle/bus/truck, not rickshaw/qingqi).
    known = ("car", "motorcycle", "bus", "truck")
    samples = [
        ImageEvalSample(
            image_id="day_1",
            lighting="day",
            ground_truth=(
                GroundTruthBox((0.0, 0.0, 20.0, 20.0), 0, "car"),
                GroundTruthBox((50.0, 50.0, 80.0, 80.0), 4, "rickshaw"),
            ),
            predictions=(
                PredictedBox((0.0, 0.0, 20.0, 20.0), 0.9, 0, "car"),
                # Model mistakes rickshaw for truck:
                PredictedBox((50.0, 50.0, 80.0, 80.0), 0.8, 3, "truck"),
            ),
        ),
        ImageEvalSample(
            image_id="night_1",
            lighting="night",
            ground_truth=(
                GroundTruthBox((0.0, 0.0, 20.0, 20.0), 0, "car"),
                GroundTruthBox((40.0, 40.0, 60.0, 60.0), 5, "qingqi"),
            ),
            predictions=(
                # Missed car at night, plus a background FP motorcycle:
                PredictedBox((100.0, 100.0, 120.0, 120.0), 0.6, 1, "motorcycle"),
            ),
        ),
    ]

    summary = evaluate_dataset(samples, CLASSES, known_class_names=known)
    by_name = {cm.class_name: cm for cm in summary.classes}
    assert by_name["rickshaw"].ap50 == 0.0
    assert by_name["qingqi"].ap50 == 0.0
    assert summary.map50_known_classes is not None
    # Known present class is only "car" (1 of 2 matched -> AP50 ~ 51/101)
    assert summary.map50_known_classes == pytest.approx(51.0 / 101.0)
    # Present classes are car, rickshaw, qingqi -> mean is (51/101 + 0 + 0) / 3
    assert summary.map50_present_classes == pytest.approx((51.0 / 101.0) / 3.0)

    # Day vs night breakdown
    assert set(summary.by_lighting) == {"day", "night"}
    assert summary.by_lighting["day"].map50_known_classes == pytest.approx(1.0)
    assert summary.by_lighting["night"].map50_known_classes == pytest.approx(0.0)

    # Confusion matrix captures rickshaw->truck confusion, qingqi->background FN, background->motorcycle FP
    cm = summary.confusion_matrix
    assert cm["car"]["car"] == 1
    assert cm["car"][BACKGROUND_LABEL] == 1
    assert cm["rickshaw"]["truck"] == 1
    assert cm["qingqi"][BACKGROUND_LABEL] == 1
    assert cm[BACKGROUND_LABEL]["motorcycle"] == 1

    # Report formatters produce valid dict and Markdown
    as_dict = summary_to_dict(summary, {"weights": "models/yolo26n.pt"})
    assert as_dict["num_images"] == 2
    assert "day" in as_dict["by_lighting"]
    md = format_markdown_report(summary, "Baseline Test", {"weights": "models/yolo26n.pt"})
    assert "# Baseline Test" in md
    assert "Day vs Night Breakdown" in md
    assert "| rickshaw |" in md


def test_collect_failures_finds_miss_mismatch_fp_and_localization() -> None:
    samples = [
        ImageEvalSample(
            image_id="img1",
            lighting="day",
            ground_truth=(
                GroundTruthBox((0.0, 0.0, 40.0, 40.0), 0, "car"),
                GroundTruthBox((50.0, 50.0, 90.0, 90.0), 4, "rickshaw"),
                GroundTruthBox((100.0, 0.0, 140.0, 40.0), 6, "van"),
                GroundTruthBox((150.0, 0.0, 190.0, 40.0), 1, "motorcycle"),
            ),
            predictions=(
                PredictedBox((0.0, 0.0, 40.0, 16.0), 0.90, 0, "car"),  # IoU 0.40 loc
                PredictedBox((50.0, 50.0, 90.0, 90.0), 0.88, 3, "truck"),  # mismatch
                PredictedBox((200.0, 200.0, 240.0, 240.0), 0.95, 0, "car"),  # FP
                PredictedBox((10.0, 10.0, 20.0, 20.0), 0.10, 1, "motorcycle"),  # below conf
            ),
        )
    ]

    failures = collect_failures(samples, operating_confidence=0.25, iou_threshold=0.50)
    by_type = {failure.failure_type: failure for failure in failures}
    assert set(by_type) == {
        FAILURE_LOCALIZATION,
        FAILURE_CLASS_MISMATCH,
        FAILURE_FALSE_POSITIVE,
        FAILURE_MISS,
    }
    assert by_type[FAILURE_LOCALIZATION].class_name == "car"
    assert by_type[FAILURE_CLASS_MISMATCH].class_name == "rickshaw"
    assert by_type[FAILURE_CLASS_MISMATCH].pred_class_name == "truck"
    assert by_type[FAILURE_MISS].class_name in {"van", "motorcycle"}
    assert by_type[FAILURE_FALSE_POSITIVE].class_name == "car"


def test_rank_failures_prefers_misses_then_rare_classes_on_ties() -> None:
    samples = [
        ImageEvalSample(
            image_id="img_common",
            lighting="night",
            ground_truth=(GroundTruthBox((0.0, 0.0, 20.0, 20.0), 0, "car"),),
            predictions=(),
        ),
        ImageEvalSample(
            image_id="img_rare",
            lighting="day",
            ground_truth=(GroundTruthBox((0.0, 0.0, 20.0, 20.0), 4, "rickshaw"),),
            predictions=(
                PredictedBox((80.0, 80.0, 100.0, 100.0), 0.99, 0, "car"),
            ),
        ),
    ]
    ranked = rank_failures(
        collect_failures(samples),
        rare_classes=("rickshaw", "qingqi", "ambulance"),
        max_failures=2,
    )
    assert [failure.failure_type for failure in ranked] == [FAILURE_MISS, FAILURE_MISS]
    assert ranked[0].class_name == "rickshaw"
    assert ranked[1].class_name == "car"
