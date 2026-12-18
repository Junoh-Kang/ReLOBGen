"""Deterministic file splits and target-subset selection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np


_FILENAME_DATE_RE = re.compile(r"(?<![A-Za-z0-9])(\d{8})(?![A-Za-z0-9])")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class DateSplit:
    message_paths: tuple[Path, ...]
    book_paths: tuple[Path, ...] | None
    actual_date_from: date
    actual_date_to: date


@dataclass(frozen=True)
class DateSplits:
    train: DateSplit
    val: DateSplit


def _filename_date(path: Path) -> date:
    matches = _FILENAME_DATE_RE.findall(path.name)
    if len(matches) != 1:
        raise ValueError(
            f"{path.name!r} must contain exactly one valid standalone YYYYMMDD date"
        )
    try:
        return datetime.strptime(matches[0], "%Y%m%d").date()
    except ValueError:
        raise ValueError(
            f"{path.name!r} must contain exactly one valid standalone YYYYMMDD date"
        ) from None


def _index_paths(
    paths: Sequence[str | Path],
    file_kind: str,
) -> dict[date, Path]:
    paths_by_date: dict[date, Path] = {}
    for path_value in paths:
        path = Path(path_value)
        file_date = _filename_date(path)
        if file_date in paths_by_date:
            existing_path = paths_by_date[file_date]
            raise ValueError(
                f"duplicate {file_kind} date: {file_date.isoformat()}; "
                f"conflicting files: {existing_path}, {path}"
            )
        paths_by_date[file_date] = path
    return paths_by_date


def _select_split(
    split_name: str,
    messages_by_date: dict[date, Path],
    books_by_date: dict[date, Path] | None,
    date_from: date,
    date_to: date,
    expected_days: int,
) -> DateSplit:
    if (
        isinstance(expected_days, bool)
        or not isinstance(expected_days, int)
        or expected_days <= 0
    ):
        raise ValueError(f"{split_name}_days must be a positive non-boolean integer")
    selected_dates = sorted(
        value for value in messages_by_date if date_from <= value <= date_to
    )
    if len(selected_dates) != expected_days:
        discovered_values = ", ".join(
            value.isoformat() for value in sorted(messages_by_date)
        )
        selected_values = ", ".join(value.isoformat() for value in selected_dates)
        raise ValueError(
            f"{split_name} date-count mismatch: "
            f"configured range={date_from.isoformat()}..{date_to.isoformat()}, "
            f"expected days={expected_days}, "
            f"actual selected days={len(selected_dates)}, "
            f"discovered dates=[{discovered_values}], "
            f"selected dates=[{selected_values}]"
        )
    return DateSplit(
        message_paths=tuple(messages_by_date[value] for value in selected_dates),
        book_paths=(
            tuple(books_by_date[value] for value in selected_dates)
            if books_by_date is not None
            else None
        ),
        actual_date_from=selected_dates[0],
        actual_date_to=selected_dates[-1],
    )


def _require_ordered_range(
    split_name: str,
    date_from: date,
    date_to: date,
) -> None:
    if date_from > date_to:
        raise ValueError(
            f"{split_name}_date_from must be on or before {split_name}_date_to"
        )


def _parse_iso_date(field_name: str, value: object) -> date:
    try:
        if not isinstance(value, str) or _ISO_DATE_RE.fullmatch(value) is None:
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"{field_name} must be an ISO date in YYYY-MM-DD format"
        ) from None


def select_date_splits(
    message_paths: Sequence[str | Path],
    book_paths: Sequence[str | Path] | None = None,
    *,
    train_date_from: str,
    train_date_to: str,
    train_days: int,
    val_date_from: str,
    val_date_to: str,
    val_days: int,
) -> DateSplits:
    """Select chronological train and validation file partitions."""
    train_from = _parse_iso_date("train_date_from", train_date_from)
    train_to = _parse_iso_date("train_date_to", train_date_to)
    val_from = _parse_iso_date("val_date_from", val_date_from)
    val_to = _parse_iso_date("val_date_to", val_date_to)
    _require_ordered_range("train", train_from, train_to)
    _require_ordered_range("val", val_from, val_to)
    if train_to >= val_from:
        raise ValueError("train_date_to must be before val_date_from")

    messages_by_date = _index_paths(message_paths, "message")
    books_by_date = _index_paths(book_paths, "book") if book_paths is not None else None
    if books_by_date is not None:

        def is_training_date(value: date) -> bool:
            return train_from <= value <= train_to or val_from <= value <= val_to

        message_dates = {value for value in messages_by_date if is_training_date(value)}
        book_dates = {value for value in books_by_date if is_training_date(value)}
        if message_dates != book_dates:
            missing_books = sorted(message_dates - book_dates)
            missing_messages = sorted(book_dates - message_dates)
            raise ValueError(
                "message/book date sets differ: "
                f"missing book dates={[value.isoformat() for value in missing_books]}, "
                "missing message dates="
                f"{[value.isoformat() for value in missing_messages]}"
            )

    return DateSplits(
        train=_select_split(
            "train",
            messages_by_date,
            books_by_date,
            train_from,
            train_to,
            train_days,
        ),
        val=_select_split(
            "val",
            messages_by_date,
            books_by_date,
            val_from,
            val_to,
            val_days,
        ),
    )


def _canonical_hash(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_target_subset_manifest(
    dataset,
    *,
    num_messages: int,
    seed: int,
) -> dict[str, Any]:
    """Select a deterministic, file-balanced set of target messages."""
    if num_messages <= 0:
        raise ValueError("num_messages must be positive")
    if num_messages > len(dataset):
        raise ValueError(
            f"num_messages={num_messages} exceeds validation dataset size={len(dataset)}"
        )

    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dataset_index in range(len(dataset)):
        identity = dataset.sequence_identity(dataset_index)
        by_file[identity["file"]].append(identity)

    source_files = []
    for file_type, paths in (
        ("message", dataset.message_files),
        ("book", getattr(dataset, "book_files", [])),
    ):
        for value in paths:
            path = Path(value)
            stat = path.stat()
            source_files.append(
                {
                    "file_type": file_type,
                    "file": path.name,
                    "size_bytes": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )

    fingerprint_source = {
        "n_messages_per_sample": int(dataset.n_messages),
        "source_files": source_files,
        "files": [
            {
                "file": file_name,
                "sequence_count": len(by_file[file_name]),
                "first_target_message_index": by_file[file_name][0][
                    "target_message_index"
                ],
                "last_target_message_index": by_file[file_name][-1][
                    "target_message_index"
                ],
            }
            for file_name in sorted(by_file)
        ],
    }
    dataset_fingerprint = _canonical_hash(fingerprint_source)

    rng = np.random.default_rng(seed)
    file_order = list(sorted(by_file))
    rng.shuffle(file_order)
    shuffled = {
        file_name: [
            by_file[file_name][i] for i in rng.permutation(len(by_file[file_name]))
        ]
        for file_name in file_order
    }

    selected: list[dict[str, Any]] = []
    offsets = {file_name: 0 for file_name in file_order}
    while len(selected) < num_messages:
        made_progress = False
        for file_name in file_order:
            offset = offsets[file_name]
            if offset >= len(shuffled[file_name]):
                continue
            selected.append(shuffled[file_name][offset])
            offsets[file_name] += 1
            made_progress = True
            if len(selected) == num_messages:
                break
        if not made_progress:
            raise RuntimeError("target subset selection exhausted all candidates")

    selected.sort(key=lambda item: (item["file"], item["target_message_index"]))
    manifest = {
        "dataset_fingerprint": dataset_fingerprint,
        "selection_seed": int(seed),
        "num_messages": int(num_messages),
        "sampling": "balanced_by_file",
        "targets": selected,
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return manifest
