"""Assign numbered image sequences to train, val, or test without leaking nearby frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SequenceSpec:
    sequence_id: str
    path: Path
    split: str
    lighting: str
    id_start: int
    id_end: int
    interval_frames: int
    max_frames: int | None


@dataclass(frozen=True)
class FrameAssignment:
    source_id: int
    filename: str
    split: str
    lighting: str
    sequence_id: str


def list_numbered_images(folder: Path) -> list[tuple[int, Path]]:
    """Return `(id, path)` pairs for `123.jpg`-style files, sorted by id."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Image sequence folder not found: {folder}")

    items: list[tuple[int, Path]] = []
    for path in folder.glob("*.jpg"):
        if path.stem.isdigit():
            items.append((int(path.stem), path))
    items.sort(key=lambda item: item[0])
    return items


def validate_sequence_ranges(sequences: list[SequenceSpec]) -> None:
    """Reject inverted, overlapping, or duplicate sequence ranges."""
    seen_ids: set[str] = set()
    ordered = sorted(sequences, key=lambda spec: (spec.id_start, spec.id_end))
    previous: SequenceSpec | None = None
    for spec in ordered:
        if spec.sequence_id in seen_ids:
            raise ValueError(f"Duplicate sequence_id: {spec.sequence_id!r}")
        seen_ids.add(spec.sequence_id)
        if spec.id_start > spec.id_end:
            raise ValueError(
                f"Sequence {spec.sequence_id!r} has id_start {spec.id_start} "
                f"> id_end {spec.id_end}"
            )
        if spec.interval_frames < 1:
            raise ValueError(
                f"Sequence {spec.sequence_id!r} interval_frames must be >= 1"
            )
        if previous is not None and spec.id_start <= previous.id_end:
            raise ValueError(
                f"Sequences {previous.sequence_id!r} and {spec.sequence_id!r} overlap"
            )
        previous = spec


def sequence_frame_ids(folder: Path, spec: SequenceSpec) -> list[int]:
    """Return existing image ids that fall inside one held-out sequence."""
    return [
        source_id
        for source_id, _path in list_numbered_images(folder)
        if spec.id_start <= source_id <= spec.id_end
    ]


def sample_ids(
    source_ids: list[int], interval_frames: int, max_frames: int | None
) -> list[int]:
    """Keep every Nth id, then cap the count if `max_frames` is set."""
    if interval_frames < 1:
        raise ValueError(f"interval_frames must be >= 1, got {interval_frames}")
    sampled = source_ids[::interval_frames]
    if max_frames is not None:
        sampled = sampled[:max_frames]
    return sampled


def assign_sequence_splits(
    folder: Path,
    holdout_sequences: list[SequenceSpec],
    train_split: str = "train",
) -> list[FrameAssignment]:
    """Label every numbered image as train, unless it sits in a hold-out range."""
    validate_sequence_ranges(holdout_sequences)
    holdout_by_id: dict[int, SequenceSpec] = {}
    for spec in holdout_sequences:
        for source_id in range(spec.id_start, spec.id_end + 1):
            holdout_by_id[source_id] = spec

    assignments: list[FrameAssignment] = []
    for source_id, path in list_numbered_images(folder):
        spec = holdout_by_id.get(source_id)
        if spec is None:
            assignments.append(
                FrameAssignment(
                    source_id=source_id,
                    filename=path.name,
                    split=train_split,
                    lighting="",
                    sequence_id="",
                )
            )
            continue
        assignments.append(
            FrameAssignment(
                source_id=source_id,
                filename=path.name,
                split=spec.split,
                lighting=spec.lighting,
                sequence_id=spec.sequence_id,
            )
        )
    return assignments


def train_ids(assignments: list[FrameAssignment], train_split: str = "train") -> set[int]:
    return split_ids(assignments, train_split)


def split_ids(assignments: list[FrameAssignment], split: str) -> set[int]:
    return {item.source_id for item in assignments if item.split == split}


def holdout_ids(assignments: list[FrameAssignment], train_split: str = "train") -> set[int]:
    return {item.source_id for item in assignments if item.split != train_split}


def assert_disjoint_splits(
    assignments: list[FrameAssignment], train_split: str = "train"
) -> None:
    """Reject any source id that appears in more than one split."""
    ids_by_split: dict[str, set[int]] = {}
    for item in assignments:
        ids_by_split.setdefault(item.split, set()).add(item.source_id)

    split_names = sorted(ids_by_split)
    for index, left_name in enumerate(split_names):
        for right_name in split_names[index + 1 :]:
            overlap = ids_by_split[left_name] & ids_by_split[right_name]
            if overlap:
                sample = ", ".join(str(source_id) for source_id in sorted(overlap)[:8])
                raise ValueError(
                    f"Splits {left_name!r} and {right_name!r} share source ids: {sample}"
                )

    overlap = train_ids(assignments, train_split) & holdout_ids(assignments, train_split)
    if overlap:
        sample = ", ".join(str(source_id) for source_id in sorted(overlap)[:8])
        raise ValueError(f"Train and hold-out splits share source ids: {sample}")
