"""Validation for replayable LOBSTER-style and processed LOBS5 artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np

from relobgen.data.book_representation import RAW_L2, RAW_L2_WIDTH


_LOG_VALUE_RE = re.compile(r"^(?P<key>[A-Za-z_]+)=(?P<value>[0-9]+)$")


@dataclass(frozen=True)
class DatasetValidationResult:
    errors: tuple[str, ...]
    counts: dict[str, int]
    totals: dict[str, int]

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_preprocessed_dataset(
    *,
    raw_root: Path,
    lobster_root: Path,
    processed_root: Path,
    expected_files: int | None = None,
    msg_seq_len: int = 500,
    market_start_s: int = 34_200,
    market_end_s: int = 57_600,
    book_representation: str = RAW_L2,
) -> DatasetValidationResult:
    """Validate file pairing, replay row counts, and processed array structure."""
    errors: list[str] = []
    totals = {
        "emitted_message_rows": 0,
        "orderbook_rows_written": 0,
        "processed_message_rows": 0,
        "processed_book_rows": 0,
        "regular_session_rows": 0,
        "valid_full_sequences": 0,
    }

    if expected_files is not None and expected_files <= 0:
        errors.append(f"expected_files must be positive, got {expected_files}")
    if msg_seq_len <= 0:
        errors.append(f"msg_seq_len must be positive, got {msg_seq_len}")
    if market_start_s >= market_end_s:
        errors.append(
            "market_start_s must be less than market_end_s, "
            f"got {market_start_s} >= {market_end_s}"
        )
    if book_representation != RAW_L2:
        errors.append(
            f"book_representation must be {RAW_L2!r}, got {book_representation!r}"
        )

    sanity_root = lobster_root / "sanity"
    for root, label in (
        (raw_root, "raw root"),
        (lobster_root, "LOBSTER-style root"),
        (sanity_root, "LOBSTER-style sanity root"),
        (processed_root, "LOBS5 processed root"),
    ):
        _require_root(root, label, errors)

    raw_files = _index_raw_mbo_files(raw_root, errors)
    message_files = _index_files(lobster_root, "*_message.csv", "_message.csv")
    orderbook_files = _index_files(
        lobster_root, "*_orderbook_10.csv", "_orderbook_10.csv"
    )
    message_logs = _index_files(sanity_root, "*_message.log", "_message.log")
    orderbook_logs = _index_files(sanity_root, "*_orderbook.log", "_orderbook.log")
    message_arrays = _index_files(
        processed_root, "*_message_proc.npy", "_message_proc.npy"
    )
    book_arrays = _index_files(
        processed_root, "*_orderbook_10_proc.npy", "_orderbook_10_proc.npy"
    )
    counts = {
        "raw_csv": len(raw_files),
        "lobster_message_csv": len(message_files),
        "lobster_orderbook_10_csv": len(orderbook_files),
        "message_logs": len(message_logs),
        "orderbook_logs": len(orderbook_logs),
        "processed_message_proc": len(message_arrays),
        "processed_orderbook_10_proc": len(book_arrays),
    }

    expected = len(raw_files) if expected_files is None else expected_files
    for label, files in (
        ("raw .mbo.csv", raw_files),
        ("LOBSTER message CSV", message_files),
        ("LOBSTER orderbook_10 CSV", orderbook_files),
        ("message log", message_logs),
        ("orderbook log", orderbook_logs),
        ("processed message array", message_arrays),
        ("processed orderbook_10 array", book_arrays),
    ):
        if len(files) != expected:
            errors.append(f"expected {expected} {label} file(s), found {len(files)}")
    raw_stems = set(raw_files)
    for label, files in (
        ("LOBSTER message CSV", message_files),
        ("LOBSTER orderbook_10 CSV", orderbook_files),
        ("message log", message_logs),
        ("orderbook log", orderbook_logs),
        ("processed message array", message_arrays),
        ("processed orderbook_10 array", book_arrays),
    ):
        _compare_stems(raw_stems, set(files), label, errors)
    for stem in sorted(raw_stems):
        if stem in message_logs and stem in orderbook_logs:
            emitted = _read_log_value(
                message_logs[stem], "emitted_message_rows", errors
            )
            written = _read_log_value(orderbook_logs[stem], "rows_written", errors)
            if emitted is not None:
                totals["emitted_message_rows"] += emitted
            if written is not None:
                totals["orderbook_rows_written"] += written
            if emitted is not None and written is not None:
                if emitted <= 0:
                    errors.append(
                        f"{message_logs[stem]} emitted_message_rows is not "
                        f"positive: {emitted}"
                    )
                if written <= 0:
                    errors.append(
                        f"{orderbook_logs[stem]} rows_written is not positive: {written}"
                    )
                if emitted != written:
                    errors.append(
                        f"{stem}: emitted_message_rows={emitted} but rows_written={written}"
                    )

        if stem in message_arrays and stem in book_arrays:
            _check_array_pair(
                stem=stem,
                message_path=message_arrays[stem],
                book_path=book_arrays[stem],
                msg_seq_len=msg_seq_len,
                market_start_s=market_start_s,
                market_end_s=market_end_s,
                book_representation=book_representation,
                totals=totals,
                errors=errors,
            )

    if totals["valid_full_sequences"] == 0:
        errors.append(
            f"no full regular-session sequences available for msg_seq_len={msg_seq_len}"
        )

    return DatasetValidationResult(tuple(errors), counts, totals)


def _index_files(
    root: Path,
    pattern: str,
    suffix: str,
    replacement_suffix: str = "",
) -> dict[str, Path]:
    if not root.exists():
        return {}
    indexed: dict[str, Path] = {}
    for path in sorted(root.glob(pattern)):
        if path.name.endswith(suffix):
            stem = path.name[: -len(suffix)] + replacement_suffix
            indexed[stem] = path
    return indexed


def _index_raw_mbo_files(root: Path, errors: list[str]) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for pattern, suffix in (
        ("*.mbo.csv", ".mbo.csv"),
        ("*.mbo.csv.zst", ".mbo.csv.zst"),
    ):
        for path in sorted(root.glob(pattern)):
            stem = path.name[: -len(suffix)] + ".mbo"
            if stem in indexed:
                errors.append(
                    f"duplicate raw MBO stem {stem!r}: {indexed[stem]} and {path}"
                )
                continue
            indexed[stem] = path
    return indexed


def _require_root(root: Path, label: str, errors: list[str]) -> None:
    if not root.exists():
        errors.append(f"missing {label}: {root}")
    elif not root.is_dir():
        errors.append(f"{label} is not a directory: {root}")


def _compare_stems(
    expected_stems: set[str],
    actual_stems: set[str],
    label: str,
    errors: list[str],
) -> None:
    missing = sorted(expected_stems - actual_stems)
    extra = sorted(actual_stems - expected_stems)
    if missing:
        errors.append(f"missing {label} stem(s): {', '.join(_preview(missing))}")
    if extra:
        errors.append(f"extra {label} stem(s): {', '.join(_preview(extra))}")


def _preview(values: list[str], limit: int = 5) -> list[str]:
    if len(values) <= limit:
        return values
    return values[:limit] + [f"... {len(values) - limit} more"]


def _read_log_value(path: Path, key: str, errors: list[str]) -> int | None:
    values: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _LOG_VALUE_RE.match(line.strip())
        if match is not None:
            values[match.group("key")] = int(match.group("value"))
    if key not in values:
        errors.append(f"{path} missing {key}=<int>")
        return None
    return values[key]


def _read_npy_metadata(
    stem: str,
    path: Path,
    errors: list[str],
) -> tuple[tuple[int, ...], np.dtype] | None:
    try:
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            shape, _fortran_order, dtype = np.lib.format._read_array_header(
                handle, version
            )
            payload_offset = handle.tell()
    except Exception as exc:  # pragma: no cover - NumPy exception varies
        errors.append(
            f"{stem}: failed to read processed array header for {path}: {exc}"
        )
        return None

    expected_size = payload_offset + math.prod(shape) * dtype.itemsize
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        errors.append(
            f"{path} size mismatch: header expects {expected_size} byte(s), "
            f"found {actual_size}; file may be truncated or have trailing data"
        )
        return None
    if dtype.hasobject:
        errors.append(f"{path} has object dtype; processed arrays must be numeric")
        return None
    return tuple(shape), np.dtype(dtype)


def _check_array_pair(
    *,
    stem: str,
    message_path: Path,
    book_path: Path,
    msg_seq_len: int,
    market_start_s: int,
    market_end_s: int,
    book_representation: str,
    totals: dict[str, int],
    errors: list[str],
) -> None:
    message_meta = _read_npy_metadata(stem, message_path, errors)
    book_meta = _read_npy_metadata(stem, book_path, errors)
    if message_meta is None or book_meta is None:
        return

    message_shape, _message_dtype = message_meta
    book_shape, book_dtype = book_meta
    if len(message_shape) != 2:
        errors.append(f"{message_path} must be 2D, got shape {message_shape}")
        return
    if len(book_shape) != 2:
        errors.append(f"{book_path} must be 2D, got shape {book_shape}")
        return
    if message_shape[0] == 0:
        errors.append(f"{message_path} is empty")
        return
    if book_shape[0] == 0:
        errors.append(f"{book_path} is empty")
        return
    stored_book_width = RAW_L2_WIDTH
    if book_shape[1] != stored_book_width:
        errors.append(
            f"{book_path} has book width {book_shape[1]}; expected book width "
            f"{stored_book_width} for {book_representation} arrays"
        )
        return
    if book_dtype != np.dtype("int32"):
        errors.append(
            f"{book_path} has dtype {book_dtype}; expected book dtype int32"
        )
        return
    if message_shape[1] <= 8:
        errors.append(f"{message_path} does not expose time_s in column 8")
        return
    if book_shape[0] != message_shape[0] + 1:
        errors.append(
            f"{stem}: expected book_rows == message_rows + 1, "
            f"got {book_shape[0]} and {message_shape[0]}"
        )
        return

    try:
        messages = np.load(message_path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:  # pragma: no cover - NumPy exception varies
        errors.append(f"{stem}: failed to load processed message array: {exc}")
        return

    totals["processed_message_rows"] += int(message_shape[0])
    totals["processed_book_rows"] += int(book_shape[0])
    time_s = messages[:, 8]
    in_window = (time_s >= market_start_s) & (time_s < market_end_s)
    totals["regular_session_rows"] += int(in_window.sum())
    if message_shape[0] >= msg_seq_len:
        starts = range(0, message_shape[0] - msg_seq_len + 1, msg_seq_len)
        totals["valid_full_sequences"] += sum(
            bool(in_window[start : start + msg_seq_len].all()) for start in starts
        )
