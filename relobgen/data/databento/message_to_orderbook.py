"""Reconstruct LOBSTER-style orderbook rows from six-column message CSVs."""

from __future__ import annotations

import bisect
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


BOOK_CHANGING_TYPES = {1, 2, 3, 4, 6}
NO_BOOK_CHANGE_TYPES = {5}
SANITY_DIR_NAME = "sanity"
MESSAGE_STEM_SUFFIX = "_message"
FULL_BOOK_HEADER = ["message_index", "time", "asks", "bids"]


@dataclass(frozen=True)
class LobsterMessageRow:
    row_index: int
    time: str
    event_type: int
    order_id: int
    size: int
    price: int
    direction: int


@dataclass(frozen=True)
class OrderState:
    side: str
    price: int
    size: int


@dataclass(frozen=True)
class OrderBookLevel:
    price: int
    size: int


@dataclass(frozen=True)
class FullBookSnapshot:
    message_index: int
    time: str
    asks: tuple[OrderBookLevel, ...]
    bids: tuple[OrderBookLevel, ...]


@dataclass(frozen=True)
class ReconstructionResult:
    message_path: Path
    full_book_path: Path | None
    orderbook_path: Path
    log_path: Path
    messages_read: int
    rows_written: int
    warning_counts: dict[str, int]


@dataclass
class PriceLevelBook:
    asks: dict[int, int] = field(default_factory=dict)
    bids: dict[int, int] = field(default_factory=dict)
    orders: dict[int, OrderState] = field(default_factory=dict)
    _asks_sorted: list = field(default_factory=list, repr=False, compare=False)
    _bids_sorted: list = field(default_factory=list, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._rebuild_sorted()

    def _rebuild_sorted(self) -> None:
        self._asks_sorted = sorted(self.asks)
        self._bids_sorted = sorted(self.bids)

    def _insert_price(self, side: str, price: int) -> None:
        lst = self._asks_sorted if side == "A" else self._bids_sorted
        bisect.insort(lst, price)

    def _remove_price(self, side: str, price: int) -> None:
        lst = self._asks_sorted if side == "A" else self._bids_sorted
        idx = bisect.bisect_left(lst, price)
        if idx < len(lst) and lst[idx] == price:
            del lst[idx]

    @classmethod
    def from_lobster_orderbook_row(
        cls,
        row: Sequence[str],
        *,
        levels: int,
    ) -> "PriceLevelBook":
        expected_columns = levels * 4
        if len(row) < expected_columns:
            raise ValueError(
                f"Initial orderbook row has {len(row)} columns; expected at least {expected_columns}"
            )
        book = cls()
        for level in range(levels):
            offset = level * 4
            ask_price = int(row[offset])
            ask_size = int(row[offset + 1])
            bid_price = int(row[offset + 2])
            bid_size = int(row[offset + 3])
            if ask_price > 0 and ask_size > 0:
                book.asks[ask_price] = book.asks.get(ask_price, 0) + ask_size
            if bid_price > 0 and bid_size > 0:
                book.bids[bid_price] = book.bids.get(bid_price, 0) + bid_size
        book._rebuild_sorted()
        return book

    def apply(self, message: LobsterMessageRow) -> list[str]:
        if message.event_type in NO_BOOK_CHANGE_TYPES:
            return []
        if message.event_type not in BOOK_CHANGING_TYPES:
            return [f"unsupported_event_type_{message.event_type}"]
        if message.size <= 0:
            return ["non_positive_size"]
        if message.event_type == 1:
            return self._add(message)
        return self._reduce(message)

    def seed_from_post_event_message(self, message: LobsterMessageRow) -> None:
        if message.order_id == 0 or message.direction not in {-1, 1}:
            return
        side = _side_from_direction(message.direction)
        if message.event_type == 1:
            remaining = message.size
        else:
            remaining = self._levels_for_side(side).get(message.price, 0)
        if remaining > 0:
            self.orders[message.order_id] = OrderState(
                side=side,
                price=message.price,
                size=remaining,
            )

    def snapshot(self, message_index: int, time: str) -> FullBookSnapshot:
        return FullBookSnapshot(
            message_index=message_index,
            time=time,
            asks=tuple(OrderBookLevel(price, self.asks[price]) for price in self._asks_sorted),
            bids=tuple(
                OrderBookLevel(price, self.bids[price])
                for price in reversed(self._bids_sorted)
            ),
        )

    def top_lobster_row(self, levels: int) -> list[int]:
        asks = self._top_levels("A", levels)
        bids = self._top_levels("B", levels)
        values: list[int] = []
        for idx in range(levels):
            ask = asks[idx] if idx < len(asks) else OrderBookLevel(0, 0)
            bid = bids[idx] if idx < len(bids) else OrderBookLevel(0, 0)
            values.extend([ask.price, ask.size, bid.price, bid.size])
        return values

    def _add(self, message: LobsterMessageRow) -> list[str]:
        side = _side_from_direction(message.direction)
        if message.order_id in self.orders:
            old = self.orders[message.order_id]
            self._decrease_level(old.side, old.price, old.size)
        self.orders[message.order_id] = OrderState(
            side=side,
            price=message.price,
            size=message.size,
        )
        levels = self._levels_for_side(side)
        if message.price not in levels:
            self._insert_price(side, message.price)
        levels[message.price] = levels.get(message.price, 0) + message.size
        return []

    def _reduce(self, message: LobsterMessageRow) -> list[str]:
        side = _side_from_direction(message.direction)
        price = message.price
        order = self.orders.get(message.order_id)
        if order is not None and order.side == side:
            price = order.price

        warnings = self._decrease_level(side, price, message.size)
        if order is not None:
            remaining = order.size - message.size
            if remaining > 0 and message.event_type == 2:
                self.orders[message.order_id] = OrderState(
                    side=order.side,
                    price=order.price,
                    size=remaining,
                )
            elif remaining > 0 and message.event_type in {4, 6}:
                self.orders[message.order_id] = OrderState(
                    side=order.side,
                    price=order.price,
                    size=remaining,
                )
            else:
                self.orders.pop(message.order_id, None)
            if remaining < 0:
                warnings.append("order_size_underflow")
        return warnings

    def _decrease_level(self, side: str, price: int, size: int) -> list[str]:
        levels = self._levels_for_side(side)
        current = levels.get(price, 0)
        if current == 0:
            return ["missing_price_level"]
        if size >= current:
            levels.pop(price)
            self._remove_price(side, price)
            return ["level_size_underflow"] if size > current else []
        levels[price] = current - size
        return []

    def _top_levels(self, side: str, levels: int) -> list[OrderBookLevel]:
        if side == "A":
            prices = self._asks_sorted[:levels]
        else:
            prices = self._bids_sorted[-levels:][::-1]
        side_levels = self._levels_for_side(side)
        return [OrderBookLevel(price, side_levels[price]) for price in prices]

    def _levels_for_side(self, side: str) -> dict[int, int]:
        if side == "A":
            return self.asks
        if side == "B":
            return self.bids
        raise ValueError(f"Invalid side: {side}")


def reconstruct_lobster_orderbook(
    message_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    initial_orderbook_path: str | Path | None = None,
    levels: int = 10,
    overwrite: bool = False,
    audit_mode: str = "subset",
) -> ReconstructionResult:
    if audit_mode not in ("full", "subset"):
        raise ValueError(f"audit_mode must be 'full' or 'subset', got {audit_mode!r}")
    path = Path(message_path)
    if not path.exists():
        raise FileNotFoundError(f"Message CSV does not exist: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Message CSV path is a directory: {path}")

    resolved_output_dir = Path(output_dir) if output_dir is not None else path.parent
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    sanity_dir = resolved_output_dir / SANITY_DIR_NAME
    sanity_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = _orderbook_artifact_stem(path)
    full_book_path = (
        sanity_dir / f"{artifact_stem}_orderbook_full.csv" if audit_mode == "full" else None
    )
    orderbook_path = resolved_output_dir / f"{artifact_stem}_orderbook_{levels}.csv"
    log_path = sanity_dir / f"{artifact_stem}_orderbook.log"
    if full_book_path is not None:
        _validate_output_path(full_book_path, overwrite)
    _validate_output_path(orderbook_path, overwrite)
    _validate_output_path(log_path, overwrite)

    messages = _read_lobster_messages(path)
    if not messages:
        raise ValueError(f"Message CSV has no data rows: {path}")

    book, start_idx = _initial_book(messages, initial_orderbook_path, levels=levels)
    warning_counts: Counter[str] = Counter()
    rows_written = 0

    if audit_mode == "full":
        assert full_book_path is not None
        with full_book_path.open("w", newline="") as full_file, \
                orderbook_path.open("w", newline="") as ob_file:
            full_writer = csv.writer(full_file)
            ob_writer = csv.writer(ob_file)
            full_writer.writerow(FULL_BOOK_HEADER)
            if start_idx == 1:
                _write_snapshot(full_writer, book.snapshot(messages[0].row_index, messages[0].time))
                ob_writer.writerow(book.top_lobster_row(levels))
                rows_written += 1
            for message in messages[start_idx:]:
                warnings = book.apply(message)
                warning_counts.update(warnings)
                _write_snapshot(full_writer, book.snapshot(message.row_index, message.time))
                ob_writer.writerow(book.top_lobster_row(levels))
                rows_written += 1
    else:
        with orderbook_path.open("w", newline="") as ob_file:
            ob_writer = csv.writer(ob_file)
            if start_idx == 1:
                ob_writer.writerow(book.top_lobster_row(levels))
                rows_written += 1
            for message in messages[start_idx:]:
                warnings = book.apply(message)
                warning_counts.update(warnings)
                ob_writer.writerow(book.top_lobster_row(levels))
                rows_written += 1

    _write_orderbook_log(
        log_path,
        path,
        full_book_path,
        orderbook_path,
        levels,
        len(messages),
        rows_written,
        warning_counts,
    )

    return ReconstructionResult(
        message_path=path,
        full_book_path=full_book_path,
        orderbook_path=orderbook_path,
        log_path=log_path,
        messages_read=len(messages),
        rows_written=rows_written,
        warning_counts=dict(warning_counts),
    )


def extract_lobster_orderbook_from_full_book(
    full_book_path: str | Path,
    orderbook_path: str | Path,
    *,
    levels: int = 10,
    overwrite: bool = False,
) -> int:
    full_path = Path(full_book_path)
    output_path = Path(orderbook_path)
    _validate_input_file(full_path, "Full book artifact")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_output_path(output_path, overwrite)

    rows_written = 0
    with output_path.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        for payload in _iter_full_book_payloads(full_path):
            writer.writerow(_lobster_row_from_snapshot_payload(payload, levels))
            rows_written += 1
    return rows_written


def _initial_book(
    messages: Sequence[LobsterMessageRow],
    initial_orderbook_path: str | Path | None,
    *,
    levels: int,
) -> tuple[PriceLevelBook, int]:
    if initial_orderbook_path is None:
        return PriceLevelBook(), 0
    initial_path = Path(initial_orderbook_path)
    _validate_input_file(initial_path, "Initial orderbook CSV")
    first_row = _read_csv_rows(initial_path)[0]
    book = PriceLevelBook.from_lobster_orderbook_row(first_row, levels=levels)
    book.seed_from_post_event_message(messages[0])
    return book, 1


def _read_lobster_messages(path: Path) -> list[LobsterMessageRow]:
    rows: list[LobsterMessageRow] = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        for row_index, row in enumerate(reader, start=1):
            if not row:
                continue
            if row_index == 1 and row[0].lower() in {"time", "timestamp"}:
                continue
            if len(row) != 6:
                raise ValueError(f"Message row {row_index} has {len(row)} columns; expected 6")
            rows.append(
                LobsterMessageRow(
                    row_index=row_index,
                    time=row[0],
                    event_type=int(row[1]),
                    order_id=int(row[2]),
                    size=int(row[3]),
                    price=int(row[4]),
                    direction=int(row[5]),
                )
            )
    return rows


def _read_csv_rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as f:
        return list(csv.reader(f))


def _validate_input_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"{label} path is a directory: {path}")


def _validate_output_path(path: Path, overwrite: bool) -> None:
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {path}")


def _orderbook_artifact_stem(message_path: Path) -> str:
    stem = message_path.stem
    if stem.endswith(MESSAGE_STEM_SUFFIX):
        return stem[: -len(MESSAGE_STEM_SUFFIX)]
    return stem


def _side_from_direction(direction: int) -> str:
    if direction == -1:
        return "A"
    if direction == 1:
        return "B"
    raise ValueError(f"Cannot infer side from direction={direction}")


def _write_snapshot(writer: csv.writer, snapshot: FullBookSnapshot) -> None:
    writer.writerow(
        [
            snapshot.message_index,
            snapshot.time,
            json.dumps(
                [[level.price, level.size] for level in snapshot.asks],
                separators=(",", ":"),
            ),
            json.dumps(
                [[level.price, level.size] for level in snapshot.bids],
                separators=(",", ":"),
            ),
        ]
    )


def _iter_full_book_payloads(path: Path):
    with path.open(newline="") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "{":
            for line in f:
                if line.strip():
                    yield json.loads(line)
            return

        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Full book CSV has no header: {path}")
        missing = sorted(set(FULL_BOOK_HEADER) - set(reader.fieldnames))
        if missing:
            raise ValueError(f"Full book CSV missing required columns {missing}: {path}")
        for row in reader:
            yield {
                "message_index": int(row["message_index"]),
                "time": row["time"],
                "asks": json.loads(row["asks"]),
                "bids": json.loads(row["bids"]),
            }


def _write_orderbook_log(
    path: Path,
    message_path: Path,
    full_book_path: Path | None,
    orderbook_path: Path,
    levels: int,
    messages_read: int,
    rows_written: int,
    warning_counts: Counter[str],
) -> None:
    lines = [
        "lobster_message_to_orderbook_reconstruction",
        f"message_csv={message_path.resolve()}",
    ]
    if full_book_path is not None:
        lines.append(f"full_orderbook_csv={full_book_path.resolve()}")
    lines.extend([
        f"orderbook_csv={orderbook_path.resolve()}",
        f"log_file={path.resolve()}",
        f"levels={levels}",
        f"messages_read={messages_read}",
        f"rows_written={rows_written}",
    ])
    lines.extend(f"warning.{key}={warning_counts[key]}" for key in sorted(warning_counts))
    path.write_text("\n".join(lines) + "\n")


def _lobster_row_from_snapshot_payload(
    payload: dict[str, object],
    levels: int,
) -> list[int]:
    asks = [OrderBookLevel(int(price), int(size)) for price, size in payload["asks"]]
    bids = [OrderBookLevel(int(price), int(size)) for price, size in payload["bids"]]
    values: list[int] = []
    for idx in range(levels):
        ask = asks[idx] if idx < len(asks) else OrderBookLevel(0, 0)
        bid = bids[idx] if idx < len(bids) else OrderBookLevel(0, 0)
        values.extend([ask.price, ask.size, bid.price, bid.size])
    return values
