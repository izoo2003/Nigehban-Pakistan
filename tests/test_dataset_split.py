"""Split tests on numbered fake frames, so no real dashcam folder is needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from traffic.detection.dataset_split import (
    SequenceSpec,
    assert_disjoint_splits,
    assign_sequence_splits,
    holdout_ids,
    sample_ids,
    split_ids,
    train_ids,
    validate_sequence_ranges,
)


def _write_frames(folder: Path, source_ids: list[int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for source_id in source_ids:
        (folder / f"{source_id}.jpg").write_bytes(b"fake")


def _range_spec(
    sequence_id: str,
    id_start: int,
    id_end: int,
    split: str = "test_set",
    lighting: str = "night",
    interval_frames: int = 2,
) -> SequenceSpec:
    return SequenceSpec(
        sequence_id=sequence_id,
        path=Path("unused"),
        split=split,
        lighting=lighting,
        id_start=id_start,
        id_end=id_end,
        interval_frames=interval_frames,
        max_frames=None,
    )


def _night_spec(
    sequence_id: str, id_start: int, id_end: int, interval_frames: int = 2
) -> SequenceSpec:
    return _range_spec(sequence_id, id_start, id_end, interval_frames=interval_frames)


def test_holdout_ids_never_enter_train(tmp_path: Path) -> None:
    folder = tmp_path / "dashcam"
    _write_frames(folder, [10, 11, 12, 20, 21, 22, 30, 31])
    sequences = [_night_spec("night_a", 20, 22), _night_spec("night_b", 30, 31)]

    assignments = assign_sequence_splits(folder, sequences)
    assert_disjoint_splits(assignments)

    assert train_ids(assignments) == {10, 11, 12}
    assert holdout_ids(assignments) == {20, 21, 22, 30, 31}
    assert train_ids(assignments).isdisjoint(holdout_ids(assignments))


def test_whole_night_range_is_held_out_even_if_not_sampled(tmp_path: Path) -> None:
    folder = tmp_path / "dashcam"
    _write_frames(folder, list(range(100, 110)))
    spec = _night_spec("night_a", 103, 107, interval_frames=3)

    assignments = assign_sequence_splits(folder, [spec])
    sampled = sample_ids(
        [item.source_id for item in assignments if item.sequence_id == "night_a"],
        spec.interval_frames,
        spec.max_frames,
    )

    assert sampled == [103, 106]
    assert holdout_ids(assignments) == {103, 104, 105, 106, 107}
    assert 104 not in train_ids(assignments)


def test_overlapping_sequences_are_rejected() -> None:
    sequences = [_night_spec("night_a", 10, 20), _night_spec("night_b", 20, 25)]
    with pytest.raises(ValueError, match="overlap"):
        validate_sequence_ranges(sequences)


def test_sample_ids_respects_interval_and_cap() -> None:
    assert sample_ids([1, 2, 3, 4, 5, 6], interval_frames=2, max_frames=2) == [1, 3]


def test_val_ids_never_enter_train_or_test(tmp_path: Path) -> None:
    folder = tmp_path / "dashcam"
    _write_frames(folder, list(range(10, 40)))
    sequences = [
        _range_spec("val_a", 16, 20, split="val", lighting="day"),
        _range_spec("test_a", 30, 34, split="test_set", lighting="night"),
        _range_spec("buffer_a", 35, 39, split="unused", lighting="night"),
    ]

    assignments = assign_sequence_splits(folder, sequences)
    assert_disjoint_splits(assignments)

    val = split_ids(assignments, "val")
    test = split_ids(assignments, "test_set")
    unused = split_ids(assignments, "unused")
    train = train_ids(assignments)

    assert val == {16, 17, 18, 19, 20}
    assert test == {30, 31, 32, 33, 34}
    assert unused == {35, 36, 37, 38, 39}
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert unused.isdisjoint(train | val | test)
