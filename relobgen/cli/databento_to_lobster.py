"""CLI for Databento MBO to LOBSTER-style message and orderbook conversion."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence


DESCRIPTION = (
    "Convert one Databento instrument directory to paired LOBSTER-style "
    "message and orderbook CSV artifacts."
)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=DESCRIPTION,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        metavar="DIR",
        help="Instrument directory containing plain *.mbo.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory where paired LOBSTER-style artifacts are written.",
    )
    parser.add_argument(
        "--orderbook-levels",
        type=int,
        default=10,
        metavar="N",
        help="Orderbook depth (default: 10).",
    )
    return parser


def _plain_mbo_csv_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    csv_files = sorted(
        (path for path in input_dir.glob("*.mbo.csv") if path.is_file()),
        key=lambda path: path.name,
    )
    if csv_files:
        return csv_files

    compressed_files = sorted(
        (path for path in input_dir.glob("*.mbo.csv.zst") if path.is_file()),
        key=lambda path: path.name,
    )
    if compressed_files:
        raise FileNotFoundError(
            "No plain *.mbo.csv files found in "
            f"{input_dir}; compressed *.mbo.csv.zst inputs are not supported by "
            "this command. Decompress these files first: "
            + ", ".join(str(path) for path in compressed_files)
        )
    raise FileNotFoundError(f"No plain *.mbo.csv files found in {input_dir}")


def _required_output_paths(
    input_csv: Path,
    output_dir: Path,
    *,
    orderbook_levels: int,
) -> tuple[Path, ...]:
    stem = input_csv.stem
    sanity_dir = output_dir / "sanity"
    return (
        output_dir / f"{stem}_message.csv",
        sanity_dir / f"{stem}_message_audit.csv",
        sanity_dir / f"{stem}_message.log",
        output_dir / f"{stem}_orderbook_{orderbook_levels}.csv",
        sanity_dir / f"{stem}_orderbook.log",
    )


def _output_set_state(paths: Sequence[Path]) -> tuple[str, list[Path]]:
    existing = [path for path in paths if path.exists() or path.is_symlink()]
    if not existing:
        return "missing", []
    if len(existing) == len(paths) and all(
        path.is_file() and not path.is_symlink() for path in paths
    ):
        return "complete", []
    return "partial", existing


def run_command(args: argparse.Namespace) -> int:
    from relobgen.data.databento.mbo_to_message import convert_mbo_csv_to_lobster_messages
    from relobgen.data.databento.message_to_orderbook import reconstruct_lobster_orderbook

    csv_files = _plain_mbo_csv_files(args.input)
    plans: list[tuple[Path, str]] = []
    incomplete: list[tuple[Path, list[Path]]] = []
    for input_csv in csv_files:
        paths = _required_output_paths(
            input_csv,
            args.output,
            orderbook_levels=args.orderbook_levels,
        )
        state, existing = _output_set_state(paths)
        plans.append((input_csv, state))
        if state == "partial":
            incomplete.append((input_csv, existing))

    if incomplete:
        details = "; ".join(
            f"{input_csv}: {', '.join(str(path) for path in existing)}"
            for input_csv, existing in incomplete
        )
        raise FileExistsError(
            "Incomplete output artifact set(s); refusing to overwrite or delete "
            f"existing artifacts: {details}"
        )

    for input_csv, state in plans:
        if state == "complete":
            print(f"skipping complete artifact set: {input_csv}")
            continue

        result = convert_mbo_csv_to_lobster_messages(
            input_csv,
            args.output,
            audit_mode="subset",
        )
        print(f"message_csv:          {result.message_path}")
        print(f"audit_csv:            {result.audit_path}")
        print(f"message_log:          {result.log_path}")
        print(f"emitted_message_rows: {result.emitted_message_rows}")
        print(f"audited_groups:       {result.audited_groups}")
        print(f"audit_rows:           {result.audit_rows}")

        orderbook_result = reconstruct_lobster_orderbook(
            result.message_path,
            output_dir=args.output,
            levels=args.orderbook_levels,
            audit_mode="subset",
        )
        print(f"orderbook_csv:        {orderbook_result.orderbook_path}")
        print(f"orderbook_log:        {orderbook_result.log_path}")
        print(f"rows_written:         {orderbook_result.rows_written}")
        if orderbook_result.warning_counts:
            print(f"warnings:             {orderbook_result.warning_counts}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
