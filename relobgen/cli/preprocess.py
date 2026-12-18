"""CLI for LOBS5 preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Optional, Pattern, Sequence

_MESSAGE_FILE_RE = re.compile(r"^(?P<key>.+)_message(?:_(?P<depth>\d+))?$")
_ORDERBOOK_FILE_RE = re.compile(r"^(?P<key>.+)_orderbook(?:_(?P<depth>\d+))?$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess LOBSTER-style data.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory containing raw message/orderbook CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory where processed message and book arrays are written.",
    )
    parser.add_argument(
        "--orderbook-levels",
        type=int,
        help="Filter from present levels down to the specified number of levels.",
    )
    parser.add_argument(
        "--message-preprocessing",
        choices=("original_lobs5", "live_order"),
        required=True,
        help="Message preprocessing semantics to materialize.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess complete artifact sets, atomically replacing each output file.",
    )
    parser.add_argument(
        "--resting-order-depth",
        type=int,
        default=20,
        help=(
            "Price levels retained per side in each live-order resting-order "
            "snapshot (default: 20)."
        ),
    )
    parser.add_argument(
        "--resting-order-stride",
        type=int,
        default=500,
        help=(
            "Processed-book row interval between live-order resting-order "
            "snapshots (default: 500)."
        ),
    )
    return parser


def _pair_lobster_csv_files(
    message_files: Sequence[str],
    book_files: Sequence[str],
) -> tuple[list[str], list[str]]:
    messages_by_key = _index_csv_files_by_key(message_files, "message", _MESSAGE_FILE_RE)
    books_by_key = _index_csv_files_by_key(book_files, "orderbook", _ORDERBOOK_FILE_RE)

    message_keys = set(messages_by_key)
    book_keys = set(books_by_key)
    missing_books = sorted(message_keys - book_keys)
    missing_messages = sorted(book_keys - message_keys)
    if missing_books or missing_messages:
        errors = []
        if missing_books:
            errors.append(
                "missing orderbook CSV(s) for message key(s): "
                + ", ".join(missing_books)
            )
        if missing_messages:
            errors.append(
                "missing message CSV(s) for orderbook key(s): "
                + ", ".join(missing_messages)
            )
        raise ValueError("message/orderbook CSV mismatch: " + "; ".join(errors))

    depth_errors = []
    for key in sorted(message_keys):
        message_depth = messages_by_key[key][1]
        book_depth = books_by_key[key][1]
        if (
            message_depth is not None
            and book_depth is not None
            and message_depth != book_depth
        ):
            depth_errors.append(
                f"{key!r}: message depth {message_depth}, orderbook depth {book_depth}"
            )
    if depth_errors:
        raise ValueError(
            "message/orderbook CSV depth mismatch: " + "; ".join(depth_errors)
        )

    keys = sorted(messages_by_key)
    return (
        [messages_by_key[key][0] for key in keys],
        [books_by_key[key][0] for key in keys],
    )


def _index_csv_files_by_key(
    files: Sequence[str],
    role: str,
    pattern: Pattern[str],
) -> dict[str, tuple[str, str | None]]:
    indexed = {}
    for file in files:
        path = Path(file)
        match = pattern.match(path.stem)
        if match is None:
            raise ValueError(f"cannot parse {role} CSV filename: {path.name}")
        key = match.group("key")
        if key in indexed:
            raise ValueError(
                f"duplicate {role} CSV key {key!r}: {indexed[key][0]} and {path}"
            )
        indexed[key] = (str(path), match.group("depth"))
    return indexed


def _input_lobster_csv_files(input_dir: Path) -> tuple[list[str], list[str]]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    message_files = sorted(
        (str(path) for path in input_dir.glob("*message*.csv") if path.is_file()),
    )
    book_files = sorted(
        (str(path) for path in input_dir.glob("*orderbook*.csv") if path.is_file()),
    )
    return message_files, book_files


def _processed_output_paths(
    message_file: str,
    book_file: str,
    output_dir: Path,
) -> tuple[Path, ...]:
    paths = [
        output_dir / f"{Path(message_file).stem}_proc.npy",
        output_dir / f"{Path(book_file).stem}_proc.npy",
    ]
    return tuple(paths)


def _resting_order_output_path(message_file: str, output_dir: Path) -> Path:
    match = _MESSAGE_FILE_RE.match(Path(message_file).stem)
    if match is None:
        raise ValueError(f"cannot parse message CSV filename: {Path(message_file).name}")
    return output_dir / f"{match.group('key')}_resting_orders.npz"


def _output_set_state(
    paths: Sequence[Path],
) -> tuple[str, list[Path]]:
    existing = [path for path in paths if path.exists() or path.is_symlink()]
    if not existing:
        return "missing", []
    if len(existing) == len(paths) and all(
        path.is_file() and not path.is_symlink() for path in paths
    ):
        return "complete", []
    return "partial", existing


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Live-order output always includes resting-order snapshots, which
    # reference-selection training and rollouts consume.
    write_snapshots = args.message_preprocessing == "live_order"
    if write_snapshots and args.resting_order_depth <= 0:
        parser.error("--resting-order-depth must be positive")
    if write_snapshots and args.resting_order_stride <= 0:
        parser.error("--resting-order-stride must be positive")

    if args.output.exists() and not args.output.is_dir():
        parser.error(f"output path is not a directory: {args.output}")
    message_files, book_files = _input_lobster_csv_files(args.input)

    print("found", len(message_files), "message files")
    print("found", len(book_files), "book files")
    try:
        message_files, book_files = _pair_lobster_csv_files(message_files, book_files)
    except ValueError as exc:
        parser.error(str(exc))
    print("paired", len(message_files), "message/orderbook file sets")

    plans: list[tuple[str, str, str]] = []
    incomplete: list[tuple[str, list[Path]]] = []
    for message_file, book_file in zip(message_files, book_files):
        base_output_paths = list(
            _processed_output_paths(message_file, book_file, args.output)
        )
        base_state, base_existing = _output_set_state(base_output_paths)
        snapshot_path = _resting_order_output_path(message_file, args.output)
        snapshot_present = snapshot_path.exists() or snapshot_path.is_symlink()
        snapshot_complete = snapshot_path.is_file() and not snapshot_path.is_symlink()

        state = base_state
        existing = base_existing
        if write_snapshots:
            if base_state == "complete" and not snapshot_present:
                state = "snapshot_missing"
            elif base_state == "complete" and snapshot_complete:
                state = "complete"
            elif base_state == "missing" and not snapshot_present:
                state = "missing"
            else:
                state = "partial"
                existing = [*base_existing]
                if base_state == "complete":
                    existing = base_output_paths
                if snapshot_present:
                    existing.append(snapshot_path)
        plans.append((message_file, book_file, state))
        if state == "partial":
            incomplete.append((message_file, existing))
    if incomplete:
        details = "; ".join(
            f"{message_file}: {', '.join(str(path) for path in existing)}"
            for message_file, existing in incomplete
        )
        parser.error(
            "incomplete processed output artifact set(s); refusing to overwrite "
            f"or delete existing artifacts: {details}"
        )

    from relobgen.data.preproc import (
        process_book_files,
        process_live_order_files,
        process_message_files,
    )

    for message_file, book_file, state in plans:
        if state == "complete" and not args.overwrite:
            print(f"skipping complete artifact set: {message_file}")
            continue

        if state == "snapshot_missing" and not args.overwrite:
            print(f"processing resting-order snapshots: {message_file}")
            process_live_order_files(
                [message_file],
                [book_file],
                args.output,
                filter_above_lvl=args.orderbook_levels,
                resting_order_snapshots=True,
                resting_order_depth=args.resting_order_depth,
                resting_order_stride=args.resting_order_stride,
                write_messages=False,
            )
            continue

        if args.message_preprocessing == "live_order":
            print(f"processing live-order dataset: {message_file}")
            process_live_order_files(
                [message_file],
                [book_file],
                args.output,
                filter_above_lvl=args.orderbook_levels,
                overwrite=args.overwrite,
                resting_order_snapshots=True,
                resting_order_depth=args.resting_order_depth,
                resting_order_stride=args.resting_order_stride,
            )
        else:
            print(f"processing messages: {message_file}")
            process_message_files(
                [message_file],
                [book_file],
                args.output,
                filter_above_lvl=args.orderbook_levels,
                overwrite=args.overwrite,
            )
            print(f"processing books: {book_file}")
            process_book_files(
                [message_file],
                [book_file],
                args.output,
                filter_above_lvl=args.orderbook_levels,
                overwrite=args.overwrite,
            )
    print("DONE")


if __name__ == "__main__":
    main()
