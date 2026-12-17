"""IoU and detection matching, without a model or video."""

from __future__ import annotations

import pytest

from traffic.detection.compare import iou, match_detections
from traffic.detection.detector import Detection


def _det(xyxy: tuple[float, float, float, float], class_id: int = 2) -> Detection:
    return Detection(xyxy=xyxy, confidence=0.9, class_id=class_id, class_name=str(class_id))


def test_iou_identical_boxes_is_one() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint_boxes_is_zero() -> None:
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_touching_edges_is_zero() -> None:
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_iou_partial_overlap() -> None:
    # Overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iou_box_inside_box() -> None:
    assert iou((0, 0, 10, 10), (2, 2, 7, 7)) == pytest.approx(25 / 100)


def test_iou_is_symmetric() -> None:
    a, b = (0, 0, 10, 10), (3, 4, 12, 9)
    assert iou(a, b) == pytest.approx(iou(b, a))


def test_match_identical_sets() -> None:
    boxes = [_det((0, 0, 10, 10)), _det((50, 50, 80, 70), class_id=5)]
    result = match_detections(boxes, boxes, 0.5)
    assert result.matched == 2
    assert result.reference_total == 2
    assert result.other_total == 2
    assert result.iou_sum == pytest.approx(2.0)


def test_match_ignores_class_mismatch() -> None:
    result = match_detections([_det((0, 0, 10, 10), 2)], [_det((0, 0, 10, 10), 7)], 0.5)
    assert result.matched == 0


def test_match_respects_threshold() -> None:
    reference = [_det((0, 0, 10, 10))]
    other = [_det((5, 0, 15, 10))]  # IoU 1/3
    assert match_detections(reference, other, 0.5).matched == 0
    assert match_detections(reference, other, 0.3).matched == 1


def test_each_box_matches_at_most_once() -> None:
    reference = [_det((0, 0, 10, 10))]
    other = [_det((0, 0, 10, 10)), _det((1, 0, 11, 10))]
    result = match_detections(reference, other, 0.5)
    assert result.matched == 1
    assert result.other_total == 2
    assert result.iou_sum == pytest.approx(1.0)


def test_greedy_prefers_best_pair() -> None:
    reference = [_det((0, 0, 10, 10)), _det((2, 0, 12, 10))]
    other = [_det((2, 0, 12, 10))]
    result = match_detections(reference, other, 0.5)
    assert result.matched == 1
    assert result.iou_sum == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("reference", "other"),
    [([], []), ([_det((0, 0, 10, 10))], []), ([], [_det((0, 0, 10, 10))])],
)
def test_match_with_empty_inputs(reference: list[Detection], other: list[Detection]) -> None:
    result = match_detections(reference, other, 0.5)
    assert result.matched == 0
    assert result.reference_total == len(reference)
    assert result.other_total == len(other)
