from __future__ import annotations
import os
import jax
import jax.numpy as jnp
import argparse
from pathlib import Path
import tempfile
from typing import Any, NamedTuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
from glob import glob
from decimal import Decimal
from functools import partial
# import relobgen.tokenization.encoding as encoding

from relobgen.data.book_representation import (
    RAW_L2,
    RAW_L2_LEVELS,
    model_book_from_l2,
    reference_price_from_best_quotes,
)
from relobgen.data.processed_messages import (
    NA_VALUE,
    SIZE_CAP,
    TICK_SIZE,
    preprocess_lobster_messages,
)
from relobgen.data.resting_order_snapshots import save_resting_order_snapshots


LIVE_ORDER_EVENT_TYPES = frozenset({1, 2, 3, 4, 6})
EMITTED_EVENT_TYPES = frozenset({1, 2, 3, 4})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="where to load data from",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="where to save processed data",
    )
    parser.add_argument(
        "--filter_above_lvl",
        type=int,
        help=(
            "filters down from levels present in the data to specified number "
            "of price levels"
        ),
    )
    parser.add_argument("--skip_existing", action="store_true", default=False)
    parser.add_argument(
        "--artifacts",
        choices=("all", "messages", "books"),
        default="all",
    )
    return parser


class LiveOrderReplayError(ValueError):
    """A source row contradicts the live-order state reconstructed so far."""

    def __init__(self, row: int, order_id: int, reason: str) -> None:
        self.row = row
        self.order_id = order_id
        self.reason = reason
        super().__init__(f"row {row}, order_id {order_id}: {reason}")


class _LiveOrder(NamedTuple):
    direction: int
    price_abs: int
    remaining: int
    time_s: int
    time_ns: int


class _RestingOrderSnapshotArrays(NamedTuple):
    offsets: np.ndarray
    orders: np.ndarray


@partial(jax.jit, static_argnums=(1, 2))
@partial(
    jax.vmap,
    in_axes=(0, None, None),
    out_axes=0,
)
def transform_L2_state(
    book: jax.Array,
    price_levels: int,
    tick_size: int = 100,
    # divide_by: int = 1,
) -> jax.Array:
    """Convert an interleaved absolute L2 row to the canonical model grid."""
    return model_book_from_l2(
        book,
        book_grid_levels=price_levels,
        tick_size=tick_size,
    )


def load_message_df(m_f: str) -> pd.DataFrame:
    cols = ["time", "event_type", "order_id", "size", "price", "direction"]
    messages = pd.read_csv(
        m_f,
        names=cols,
        usecols=cols,
        index_col=False,
        dtype={
            #'time': 'float64',
            "time": str,
            "event_type": "int32",
            "order_id": "int32",
            "size": "int32",
            "price": "int32",
            "direction": "int32",
        },
    )
    messages.time = messages.time.apply(lambda x: Decimal(x))
    return messages


def preprocess_live_order_messages(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    filter_above_lvl: Optional[int] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess one complete LOBSTER-style stream with live-order references."""
    processed, audit, _ = _preprocess_live_order_artifacts(
        messages,
        book,
        filter_above_lvl=filter_above_lvl,
    )
    return processed, audit


def _preprocess_live_order_artifacts(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    *,
    filter_above_lvl: Optional[int] = None,
    resting_order_depth: Optional[int] = None,
    resting_order_stride: Optional[int] = None,
) -> tuple[
    np.ndarray,
    dict[str, Any],
    Optional[_RestingOrderSnapshotArrays],
]:
    if len(messages) != len(book):
        raise ValueError(
            "message/orderbook row mismatch: "
            f"{len(messages)} messages and {len(book)} book rows"
        )
    if (resting_order_depth is None) != (resting_order_stride is None):
        raise ValueError("resting-order depth and stride must be provided together")
    if resting_order_depth is not None and resting_order_depth <= 0:
        raise ValueError("resting-order depth must be positive")
    if resting_order_stride is not None and resting_order_stride <= 0:
        raise ValueError("resting-order stride must be positive")
    int32 = np.iinfo(np.int32)
    if resting_order_depth is not None and resting_order_depth > int32.max:
        raise ValueError("resting-order depth does not fit in int32")
    if resting_order_stride is not None and resting_order_stride > int32.max:
        raise ValueError("resting-order stride does not fit in int32")

    snapshot_source_positions: frozenset[int] = frozenset()
    if resting_order_stride is not None:
        selected_messages, _ = _select_output_book_rows(
            messages,
            book,
            filter_above_lvl=filter_above_lvl,
        )
        selected_positions = messages.index.get_indexer(selected_messages.index)
        if np.any(selected_positions < 0):
            raise RuntimeError("filtered book rows are not present in the source stream")
        snapshot_source_positions = frozenset(
            int(position)
            for position in selected_positions[::resting_order_stride]
        )

    annotations, replay_audit, snapshots = _replay_live_order_annotations(
        messages,
        book,
        snapshot_source_positions=snapshot_source_positions,
        resting_order_depth=resting_order_depth,
    )
    output_messages = messages.copy()
    modification_mask = output_messages.event_type.isin((2, 3, 4))
    output_messages.loc[modification_mask, "price"] = annotations.loc[
        output_messages.index[modification_mask], "price_ref"
    ]
    output_book = book
    if filter_above_lvl is not None:
        output_messages, output_book = filter_by_lvl(
            output_messages,
            output_book,
            filter_above_lvl,
        )
    emitted_indices = output_messages.index[
        output_messages.event_type.isin(EMITTED_EVENT_TYPES)
    ][1:]
    emitted_messages = output_messages.loc[emitted_indices]

    processed = preprocess_lobster_messages(
        output_messages,
        output_book,
        reference_features=annotations,
    )
    modification_rows = np.isin(processed[:, 1], (2, 3, 4))
    if not np.array_equal(
        processed[modification_rows, 4],
        processed[modification_rows, 10],
    ):
        raise RuntimeError("canonicalized modification price differs from price_ref")

    audit = {
        **replay_audit,
        "emitted_rows": int(len(processed)),
        "emitted_event_counts": _event_counts(emitted_messages["event_type"]),
        "output_shape": list(processed.shape),
        "output_dtype": str(processed.dtype),
    }
    return processed, audit, snapshots


def process_live_order_files(
    message_files: list[str],
    book_files: list[str],
    save_dir: str | Path,
    *,
    filter_above_lvl: Optional[int] = None,
    skip_existing: bool = False,
    overwrite: bool = False,
    resting_order_snapshots: bool = False,
    resting_order_depth: int = 20,
    resting_order_stride: int = 500,
    write_messages: bool = True,
) -> None:
    """Materialize replay-derived live-order messages and/or snapshots."""
    if len(message_files) != len(book_files):
        raise ValueError(
            "message/orderbook file count mismatch: "
            f"{len(message_files)} messages and {len(book_files)} books"
        )
    if skip_existing and overwrite:
        raise ValueError("skip_existing and overwrite are mutually exclusive")
    if not write_messages and not resting_order_snapshots:
        raise ValueError("no live-order artifact was selected")

    output_root = Path(save_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    for message_file, book_file in tqdm(
        zip(message_files, book_files),
        total=len(message_files),
    ):
        message_path = Path(message_file)
        book_path = Path(book_file)
        output_message = output_root / f"{message_path.stem}_proc.npy"
        output_book = output_root / f"{book_path.stem}_proc.npy"
        output_snapshots = None
        if resting_order_snapshots:
            output_snapshots = _resting_order_snapshot_output_path(
                message_path,
                output_root,
            )
        skip_message = not write_messages
        skip_book = not write_messages
        if write_messages:
            skip_message = _prepare_regular_output(
                output_message,
                skip_existing=skip_existing,
                overwrite=overwrite,
                role="live-order message artifact",
            )
            skip_book = _prepare_regular_output(
                output_book,
                skip_existing=skip_existing,
                overwrite=overwrite,
                role="processed raw L2 book artifact",
            )
        skip_snapshots = not resting_order_snapshots
        if resting_order_snapshots:
            if output_snapshots is None:
                raise RuntimeError("resting-order snapshot path was not resolved")
            skip_snapshots = _prepare_regular_output(
                output_snapshots,
                skip_existing=skip_existing,
                overwrite=overwrite,
                role="resting-order snapshot artifact",
            )
        if skip_message and skip_snapshots and skip_book:
            continue
        messages = load_message_df(str(message_path))
        book = pd.read_csv(book_path, index_col=False, header=None)
        processed, audit, snapshots = _preprocess_live_order_artifacts(
            messages,
            book,
            filter_above_lvl=filter_above_lvl,
            resting_order_depth=(
                resting_order_depth if not skip_snapshots else None
            ),
            resting_order_stride=(
                resting_order_stride if not skip_snapshots else None
            ),
        )
        if not skip_message:
            _atomic_save_npy(output_message, processed)
        if not skip_snapshots:
            if snapshots is None or output_snapshots is None:
                raise RuntimeError("resting-order snapshots were not captured")
            save_resting_order_snapshots(
                output_snapshots,
                offsets=snapshots.offsets,
                orders=snapshots.orders,
                depth=resting_order_depth,
                stride=resting_order_stride,
            )
        if not skip_book:
            _, selected_book = _select_output_book_rows(
                messages,
                book,
                filter_above_lvl=filter_above_lvl,
            )
            process_raw_book_memmap(selected_book, output_book)
        execution_mismatches = audit["canonicalized_execution_price_mismatches"]
        if execution_mismatches:
            print(
                "canonicalized execution price mismatches",
                execution_mismatches,
                "in",
                message_path,
            )


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp.npy",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        np.save(temporary_path, array)
        temporary_path.chmod(0o644)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _prepare_regular_output(
    path: Path,
    *,
    skip_existing: bool,
    overwrite: bool,
    role: str,
) -> bool:
    """Prepare one owned output path and report whether it should be skipped."""
    present = path.exists() or path.is_symlink()
    if not present:
        return False
    if skip_existing:
        if path.is_symlink():
            raise ValueError(
                f"existing {role} is a symbolic link, not a standalone file: {path}"
            )
        print("skipping", path)
        return True
    if not overwrite:
        raise FileExistsError(
            f"{role} already exists: {path}; use overwrite=True or skip_existing=True"
        )
    if path.is_symlink():
        path.unlink()
    return False


def _replay_live_order_annotations(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    *,
    snapshot_source_positions: frozenset[int] = frozenset(),
    resting_order_depth: Optional[int] = None,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
    Optional[_RestingOrderSnapshotArrays],
]:
    annotation_values = np.full(
        (len(messages), 4),
        NA_VALUE,
        dtype=np.int32,
    )
    event_types = messages["event_type"].to_numpy(dtype=np.int32, copy=False)
    order_ids = messages["order_id"].to_numpy(dtype=np.int64, copy=False)
    sizes = messages["size"].to_numpy(dtype=np.int64, copy=False)
    prices = messages["price"].to_numpy(dtype=np.int64, copy=False)
    directions = messages["direction"].to_numpy(dtype=np.int32, copy=False)
    times = messages["time"].to_numpy(copy=False)
    live_orders: dict[int, _LiveOrder] = {}
    peak_live_orders = 0
    resolved_references = 0
    saturated_references = 0
    max_exact_pre_event_quantity = 0
    canonicalized_execution_price_mismatches = 0
    snapshot_orders: list[np.ndarray] = []

    for position, event_type_value in enumerate(event_types):
        event_type = int(event_type_value)
        if event_type not in LIVE_ORDER_EVENT_TYPES:
            continue

        order_id = int(order_ids[position])
        size = int(sizes[position])
        direction = int(directions[position])
        if size <= 0:
            raise LiveOrderReplayError(position, order_id, "non-positive size")
        if direction not in {-1, 1}:
            raise LiveOrderReplayError(position, order_id, "invalid direction")

        if event_type == 1:
            if order_id in live_orders:
                raise LiveOrderReplayError(
                    position,
                    order_id,
                    "duplicate active add",
                )

            time_s, time_ns = _split_decimal_time(times[position])
            live_orders[order_id] = _LiveOrder(
                direction=direction,
                price_abs=int(prices[position]),
                remaining=size,
                time_s=time_s,
                time_ns=time_ns,
            )

            peak_live_orders = max(peak_live_orders, len(live_orders))
            if position in snapshot_source_positions:
                snapshot_orders.append(
                    _flatten_resting_orders(
                        live_orders,
                        resting_order_depth,
                    )
                )
            continue

        referenced = live_orders.get(order_id)
        if referenced is None:
            raise LiveOrderReplayError(position, order_id, "missing active order")
        if direction != referenced.direction:
            raise LiveOrderReplayError(position, order_id, "direction mismatch")
        if event_type in {2, 3, 6} and int(prices[position]) != referenced.price_abs:
            raise LiveOrderReplayError(
                position,
                order_id,
                "price mismatch: "
                f"{int(prices[position])} != resting {referenced.price_abs}",
            )
        if size > referenced.remaining:
            raise LiveOrderReplayError(
                position,
                order_id,
                f"reduction {size} exceeds remaining {referenced.remaining}",
            )
        if event_type == 2 and size == referenced.remaining:
            raise LiveOrderReplayError(
                position,
                order_id,
                "partial cancel exhausts the order",
            )
        if event_type == 3 and size != referenced.remaining:
            raise LiveOrderReplayError(
                position,
                order_id,
                f"delete size {size} does not equal remaining {referenced.remaining}",
            )

        if event_type in {2, 3, 4}:
            annotation_values[position] = (
                referenced.price_abs,
                min(referenced.remaining, SIZE_CAP),
                referenced.time_s,
                referenced.time_ns,
            )
            resolved_references += 1
            max_exact_pre_event_quantity = max(
                max_exact_pre_event_quantity,
                referenced.remaining,
            )
            if referenced.remaining > SIZE_CAP:
                saturated_references += 1
            if event_type == 4 and int(prices[position]) != referenced.price_abs:
                canonicalized_execution_price_mismatches += 1

        remaining = referenced.remaining - size
        if remaining == 0:
            del live_orders[order_id]
        else:
            live_orders[order_id] = referenced._replace(remaining=remaining)

        if position in snapshot_source_positions:
            snapshot_orders.append(
                _flatten_resting_orders(
                    live_orders,
                    resting_order_depth,
                )
            )

    annotations = pd.DataFrame(
        annotation_values,
        index=messages.index,
        columns=["price_ref", "size_ref", "time_s_ref", "time_ns_ref"],
    )
    snapshots = None
    if resting_order_depth is not None:
        if len(snapshot_orders) != len(snapshot_source_positions):
            raise RuntimeError("not all resting-order snapshot positions were captured")
        offsets = np.zeros(len(snapshot_orders) + 1, dtype=np.int64)
        if snapshot_orders:
            offsets[1:] = np.cumsum(
                [len(snapshot) for snapshot in snapshot_orders],
                dtype=np.int64,
            )
            orders = np.concatenate(snapshot_orders, axis=0)
        else:
            orders = np.empty((0, 6), dtype=np.int32)
        snapshots = _RestingOrderSnapshotArrays(offsets=offsets, orders=orders)

    return (
        annotations,
        {
            "input_rows": int(len(messages)),
            "input_event_counts": _event_counts(messages["event_type"]),
            "replayed_event_counts": _event_counts(
                messages.loc[
                    messages.event_type.isin(LIVE_ORDER_EVENT_TYPES),
                    "event_type",
                ]
            ),
            "peak_live_orders": peak_live_orders,
            "resolved_references": resolved_references,
            "saturated_references": saturated_references,
            "max_exact_pre_event_quantity": max_exact_pre_event_quantity,
            "canonicalized_execution_price_mismatches": (
                canonicalized_execution_price_mismatches
            ),
            "replay_failures": 0,
        },
        snapshots,
    )


def _flatten_resting_orders(
    live_orders: dict[int, _LiveOrder],
    depth: Optional[int],
) -> np.ndarray:
    if depth is None:
        raise RuntimeError("resting-order depth is required for snapshot capture")

    queues: dict[int, dict[int, list[tuple[int, _LiveOrder]]]] = {-1: {}, 1: {}}
    for order_id, order in live_orders.items():
        queues[order.direction].setdefault(order.price_abs, []).append(
            (order_id, order)
        )

    rows: list[tuple[int, int, int, int, int, int]] = []
    for direction, reverse in ((-1, False), (1, True)):
        prices = sorted(queues[direction], reverse=reverse)[:depth]
        for price in prices:
            rows.extend(
                (
                    order_id,
                    direction,
                    price,
                    order.remaining,
                    order.time_s,
                    order.time_ns,
                )
                for order_id, order in queues[direction][price]
            )

    if not rows:
        return np.empty((0, 6), dtype=np.int32)
    values = np.asarray(rows, dtype=np.int64)
    int32 = np.iinfo(np.int32)
    if np.any(values < int32.min) or np.any(values > int32.max):
        raise ValueError("resting-order snapshot value does not fit in int32")
    return values.astype(np.int32)


def _resting_order_snapshot_output_path(
    message_path: Path,
    output_root: Path,
) -> Path:
    stem = message_path.stem
    message_marker = stem.rfind("_message")
    if message_marker < 0:
        raise ValueError(f"cannot derive paired dataset key from {message_path.name}")
    suffix = stem[message_marker + len("_message") :]
    if suffix and (not suffix.startswith("_") or not suffix[1:].isdigit()):
        raise ValueError(f"cannot derive paired dataset key from {message_path.name}")
    return output_root / f"{stem[:message_marker]}_resting_orders.npz"


def _split_decimal_time(value: Decimal) -> tuple[int, int]:
    time = value if isinstance(value, Decimal) else Decimal(str(value))
    return int(time), int((time % 1) * 1_000_000_000)


def _event_counts(event_types: pd.Series) -> dict[str, int]:
    counts = event_types.value_counts().sort_index()
    return {str(int(event_type)): int(count) for event_type, count in counts.items()}


def process_message_files(
    message_files: list[str],
    book_files: list[str],
    save_dir: str,
    filter_above_lvl: Optional[int] = None,
    skip_existing: bool = False,
    overwrite: bool = False,
) -> None:

    assert len(message_files) == len(book_files)
    for m_f, b_f in tqdm(zip(message_files, book_files)):
        print(m_f)
        m_path = Path(save_dir) / (Path(m_f).stem + "_proc.npy")
        if _prepare_regular_output(
            m_path,
            skip_existing=skip_existing,
            overwrite=overwrite,
            role="processed message artifact",
        ):
            continue

        messages = load_message_df(m_f)

        book = pd.read_csv(b_f, index_col=False, header=None)
        assert len(messages) == len(book)

        if filter_above_lvl:
            book = book.iloc[:, : filter_above_lvl * 4]
            messages, book = filter_by_lvl(messages, book, filter_above_lvl)

        print("<< pre processing >>")
        m_ = preprocess_lobster_messages(messages, book)

        # save processed messages
        _atomic_save_npy(m_path, m_)
        print("saved to", m_path)


def get_price_range_for_level(book: pd.DataFrame, lvl: int) -> pd.DataFrame:
    assert lvl > 0
    assert lvl <= (book.shape[1] // 4)
    p_range = book[[(lvl - 1) * 4, (lvl - 1) * 4 + 2]]
    p_range.columns = ["p_max", "p_min"]
    return p_range


def filter_by_lvl(
    messages: pd.DataFrame, book: pd.DataFrame, lvl: int
) -> tuple[pd.DataFrame, pd.DataFrame]:

    assert messages.shape[0] == book.shape[0]
    p_range = get_price_range_for_level(book, lvl)
    messages = messages[
        (messages.price <= p_range.p_max) & (messages.price >= p_range.p_min)
    ]
    book = book.loc[messages.index]
    return messages, book


def _select_output_book_rows(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    *,
    filter_above_lvl: Optional[int],
    allowed_events: tuple[int, ...] = (1, 2, 3, 4),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_messages = messages.loc[messages.event_type.isin(allowed_events)]
    selected_book = book.loc[selected_messages.index]
    if filter_above_lvl is not None:
        selected_messages, selected_book = filter_by_lvl(
            selected_messages,
            selected_book,
            filter_above_lvl,
        )
    return selected_messages, selected_book


def process_book_files(
    message_files: list[str],
    book_files: list[str],
    save_dir: str,
    filter_above_lvl: Optional[int] = None,
    allowed_events=[1, 2, 3, 4],
    skip_existing: bool = False,
    overwrite: bool = False,
) -> None:
    for m_f, b_f in tqdm(zip(message_files, book_files)):
        print(m_f)
        print(b_f)
        b_path = Path(save_dir) / (Path(b_f).stem + "_proc.npy")
        if _prepare_regular_output(
            b_path,
            skip_existing=skip_existing,
            overwrite=overwrite,
            role="processed raw L2 book artifact",
        ):
            continue

        messages = load_message_df(m_f)

        book = pd.read_csv(b_f, index_col=False, header=None)

        messages, book = _select_output_book_rows(
            messages,
            book,
            filter_above_lvl=filter_above_lvl,
            allowed_events=tuple(allowed_events),
        )

        process_raw_book_memmap(book, b_path)


def _book_reference_prices(book: pd.DataFrame) -> pd.Series:
    """Return the tick-aligned centers used to derive raw-L2 mid-price deltas."""
    reference_prices = reference_price_from_best_quotes(
        book.iloc[:, 0],
        book.iloc[:, 2],
        tick_size=TICK_SIZE,
    )
    reference_prices = reference_prices.astype(np.int64)
    int32 = np.iinfo(np.int32)
    if ((reference_prices < int32.min) | (reference_prices > int32.max)).any():
        raise ValueError("book reference price does not fit in int32")
    return reference_prices


def _reference_price_mid_diff(reference_prices: pd.Series) -> np.ndarray:
    return reference_prices.div(TICK_SIZE).diff().fillna(0).astype(np.int32).to_numpy()


def process_raw_book_memmap(
    b: pd.DataFrame,
    output_path: str | Path,
    chunk_size: int = 1_000_000,
) -> None:
    """Write mid-price changes plus the original L2 price-volume columns."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    _require_lobster_10_slots(b, representation=RAW_L2)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    p_ref = _book_reference_prices(b)
    mid_diff = _reference_price_mid_diff(p_ref)
    out = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.int32,
        shape=(len(b), 1 + b.shape[1]),
    )
    out[:, 0] = mid_diff
    for start in range(0, len(b), chunk_size):
        end = min(start + chunk_size, len(b))
        out[start:end, 1:] = b.iloc[start:end].to_numpy(
            dtype=np.int32,
            copy=False,
        )

    out.flush()
    del out


def _require_lobster_10_slots(
    book: pd.DataFrame,
    *,
    representation: str,
) -> None:
    if book.shape[1] != 4 * RAW_L2_LEVELS:
        raise ValueError(
            f"{representation} preprocessing requires exactly "
            f"{RAW_L2_LEVELS} levels, got {book.shape[1] // 4}"
        )


if __name__ == "__main__":
    args = build_parser().parse_args()

    message_files = sorted(glob(os.path.join(args.data_dir, "*message*.csv")))
    book_files = sorted(glob(os.path.join(args.data_dir, "*orderbook*.csv")))

    print("found", len(message_files), "message files")
    print("found", len(book_files), "book files")
    print()

    if args.artifacts != "books":
        print("processing messages...")
        process_message_files(
            message_files,
            book_files,
            args.save_dir,
            filter_above_lvl=args.filter_above_lvl,
            skip_existing=args.skip_existing,
        )
    else:
        print("Skipping message processing...")
    print()

    if args.artifacts != "messages":
        print("processing books...")
        process_book_files(
            message_files,
            book_files,
            args.save_dir,
            filter_above_lvl=args.filter_above_lvl,
            skip_existing=args.skip_existing,
        )
    else:
        print("Skipping book processing...")
    print("DONE")
