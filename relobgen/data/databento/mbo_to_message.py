"""Convert Databento MBO CSV data to LOBSTER-style message CSV."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


REQUIRED_COLUMNS = {
    "ts_recv",
    "ts_event",
    "publisher_id",
    "instrument_id",
    "action",
    "side",
    "price",
    "size",
    "channel_id",
    "order_id",
    "sequence",
}
KNOWN_ACTIONS = {"A", "C", "F", "M", "N", "R", "T"}
KNOWN_SIDES = {"A", "B", "N"}
PRICE_SCALE_DIVISOR = 100_000
DATABENTO_PRICE_SCALE = 1_000_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
NANOSECONDS_PER_DAY = 86_400 * NANOSECONDS_PER_SECOND
DEFAULT_OUTPUT_DIR_NAME = "lobster_message_style"
DATABENTO_INPUT_DIR_NAME = "DATABENTO"
LOBSTER_STYLE_DIR_NAME = "LOBSTER_STYLE"
SANITY_DIR_NAME = "sanity"
SPECIAL_CASE_LOG_KEYS = (
    ("decision", "emit_cross_trade"),
    ("decision", "no_emit_trade_side_unknown"),
    ("warning", "execution_price_differs_from_book_price"),
)
AUDIT_HEADER = [
    "input_lines",
    "publisher_id",
    "instrument_id",
    "channel_id",
    "sequence",
    "pattern",
    "sides",
    "decision",
    "emitted_message_rows",
    "lobster_types",
    "lobster_directions",
    "order_ids",
    "warnings",
]
_NORMAL_DECISIONS = frozenset({
    "emit_add",
    "emit_cancel",
    "emit_delete",
    "emit_replace_as_cancel_add",
    "emit_visible_execution",
    "clear_book_reset_no_emit",
})


@dataclass(frozen=True)
class MboRow:
    line_no: int
    ts_recv: int
    ts_event: int
    publisher_id: int
    instrument_id: int
    action: str
    side: str
    price: int
    size: int
    channel_id: int
    order_id: int
    sequence: int
    symbol: str


@dataclass(frozen=True)
class OrderState:
    side: str
    price: int
    size: int


@dataclass
class PartitionState:
    initialized: bool
    orders: dict[int, OrderState]


@dataclass(frozen=True)
class LobsterMessage:
    time: str
    event_type: int
    order_id: int
    size: int
    price: int
    direction: int


@dataclass(frozen=True)
class AuditRow:
    input_lines: str
    publisher_id: int
    instrument_id: int
    channel_id: int
    sequence: int
    pattern: str
    sides: str
    decision: str
    emitted_message_rows: int
    lobster_types: str
    lobster_directions: str
    order_ids: str
    warnings: str


@dataclass(frozen=True)
class ConversionResult:
    message_path: Path
    audit_path: Path
    log_path: Path
    emitted_message_rows: int
    audited_groups: int
    audit_rows: int


def convert_mbo_csv_to_lobster_messages(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    overwrite: bool = False,
    audit_mode: str = "subset",
) -> ConversionResult:
    if audit_mode not in ("full", "subset"):
        raise ValueError(f"audit_mode must be 'full' or 'subset', got {audit_mode!r}")
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Input CSV path is a directory: {path}")

    resolved_output_dir = _resolve_output_dir(path, output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    sanity_dir = resolved_output_dir / SANITY_DIR_NAME
    sanity_dir.mkdir(parents=True, exist_ok=True)
    message_path = resolved_output_dir / f"{path.stem}_message.csv"
    audit_path = sanity_dir / f"{path.stem}_message_audit.csv"
    log_path = sanity_dir / f"{path.stem}_message.log"
    _validate_output_path(message_path, overwrite)
    _validate_output_path(audit_path, overwrite)
    _validate_output_path(log_path, overwrite)

    rows = _read_mbo_rows(path)
    messages, audit_rows, audited_groups, policy_errors = _convert_rows(rows)
    _write_messages(message_path, messages)
    rows_to_write = (
        [r for r in audit_rows if r.decision not in _NORMAL_DECISIONS or r.warnings]
        if audit_mode == "subset"
        else audit_rows
    )
    _write_audit(audit_path, rows_to_write)
    _write_conversion_log(
        log_path,
        path,
        message_path,
        audit_path,
        rows,
        messages,
        audit_rows,
        audited_groups,
    )
    if policy_errors:
        raise ValueError("; ".join(policy_errors))
    return ConversionResult(
        message_path=message_path,
        audit_path=audit_path,
        log_path=log_path,
        emitted_message_rows=len(messages),
        audited_groups=audited_groups,
        audit_rows=len(rows_to_write),
    )


def _resolve_output_dir(input_path: Path, output_dir: str | Path | None) -> Path:
    if output_dir is not None:
        return Path(output_dir)
    lobster_style_dir = _resolve_lobster_style_dir(input_path)
    if lobster_style_dir is not None:
        return lobster_style_dir
    return input_path.parent / DEFAULT_OUTPUT_DIR_NAME


def _resolve_lobster_style_dir(input_path: Path) -> Path | None:
    parts = list(input_path.parent.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == DATABENTO_INPUT_DIR_NAME:
            parts[idx] = LOBSTER_STYLE_DIR_NAME
            return Path(*parts)
    return None


def _validate_output_path(path: Path, overwrite: bool) -> None:
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {path}")


def _read_mbo_rows(path: Path) -> list[MboRow]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        _validate_columns(reader.fieldnames, path)
        rows = [
            _parse_row(line_no, row)
            for line_no, row in enumerate(reader, start=2)
        ]
    if not rows:
        raise ValueError(f"Input CSV has no data rows: {path}")
    return rows


def _validate_columns(fieldnames: Sequence[str] | None, path: Path) -> None:
    if fieldnames is None:
        raise ValueError(f"Input CSV has no header: {path}")
    missing = sorted(REQUIRED_COLUMNS - set(fieldnames))
    if missing:
        raise ValueError(f"Input CSV missing required columns {missing}: {path}")


def _parse_row(line_no: int, row: dict[str, str]) -> MboRow:
    action = row["action"]
    side = row["side"]
    if action not in KNOWN_ACTIONS:
        raise ValueError(f"Unknown Databento action at line {line_no}: {action}")
    if side not in KNOWN_SIDES:
        raise ValueError(f"Unknown Databento side at line {line_no}: {side}")

    return MboRow(
        line_no=line_no,
        ts_recv=_parse_timestamp_ns(row["ts_recv"], line_no, "ts_recv"),
        ts_event=_parse_timestamp_ns(row["ts_event"], line_no, "ts_event"),
        publisher_id=int(row["publisher_id"]),
        instrument_id=int(row["instrument_id"]),
        action=action,
        side=side,
        price=_parse_price(row["price"], action, line_no),
        size=int(row["size"]),
        channel_id=int(row["channel_id"]),
        order_id=int(row["order_id"]),
        sequence=int(row["sequence"]),
        symbol=row.get("symbol", ""),
    )


def _parse_timestamp_ns(value: str, line_no: int, field: str) -> int:
    if value.isdigit():
        return int(value)

    if not value.endswith("Z"):
        raise ValueError(f"Invalid {field} timestamp at line {line_no}: {value!r}")
    timestamp, dot, fraction = value[:-1].partition(".")
    if dot and (not fraction.isdigit() or len(fraction) > 9):
        raise ValueError(f"Invalid {field} timestamp at line {line_no}: {value!r}")
    seconds = int(
        datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%S")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    fractional_ns = int(fraction.ljust(9, "0")) if dot else 0
    return seconds * NANOSECONDS_PER_SECOND + fractional_ns


def _parse_price(value: str, action: str, line_no: int) -> int:
    if value == "" and action == "R":
        return 0
    if value.lstrip("-").isdigit():
        return int(value)
    scaled = Decimal(value) * DATABENTO_PRICE_SCALE
    if not scaled.is_finite() or scaled != scaled.to_integral_value():
        raise ValueError(f"Invalid price at line {line_no}: {value!r}")
    return int(scaled)


def _convert_rows(
    rows: Sequence[MboRow],
) -> tuple[list[LobsterMessage], list[AuditRow], int, list[str]]:
    messages: list[LobsterMessage] = []
    audit_rows: list[AuditRow] = []
    audited_groups = 0
    policy_errors: list[str] = []
    partition_states: dict[tuple[int, int, int], PartitionState] = {}
    for groups in _groups_by_partition_in_feed_order(rows):
        for idx, group in enumerate(groups):
            audited_groups += 1
            is_final_group = idx == len(groups) - 1
            partition_key = _partition_key(group[0])
            partition_state = partition_states.setdefault(
                partition_key,
                PartitionState(initialized=False, orders={}),
            )
            if not partition_state.initialized and group[0].action != "R":
                first = group[0]
                raise ValueError(
                    "Partition first group must be R before strict replay "
                    f"for publisher_id={first.publisher_id}, instrument_id={first.instrument_id}, "
                    f"channel_id={first.channel_id}, line={first.line_no}"
                )
            group_messages, group_audit_rows, policy_error = _process_group(
                group,
                partition_state,
                is_final_group,
            )
            messages.extend(group_messages)
            audit_rows.extend(group_audit_rows)
            if policy_error:
                policy_errors.append(policy_error)
    return messages, audit_rows, audited_groups, policy_errors


def _groups_by_partition_in_feed_order(rows: Sequence[MboRow]) -> list[list[list[MboRow]]]:
    partition_rows: dict[tuple[int, int, int], list[MboRow]] = {}
    partition_order: list[tuple[int, int, int]] = []
    for row in rows:
        key = _partition_key(row)
        if key not in partition_rows:
            partition_rows[key] = []
            partition_order.append(key)
        partition_rows[key].append(row)
    return [_contiguous_sequence_groups(partition_rows[key]) for key in partition_order]


def _contiguous_sequence_groups(rows: Sequence[MboRow]) -> list[list[MboRow]]:
    groups: list[list[MboRow]] = []
    current_group: list[MboRow] = []
    current_sequence: int | None = None
    for row in rows:
        if current_sequence is None or row.sequence == current_sequence:
            current_group.append(row)
            current_sequence = row.sequence
        else:
            groups.append(current_group)
            current_group = [row]
            current_sequence = row.sequence
    if current_group:
        groups.append(current_group)
    return groups


def _process_group(
    group: Sequence[MboRow],
    partition_state: PartitionState,
    is_final_group: bool,
) -> tuple[list[LobsterMessage], list[AuditRow], str | None]:
    pattern = "->".join(row.action for row in group)
    policy_error: str | None = None
    audit_group: Sequence[MboRow] = group
    if pattern == "A":
        messages, decision, warnings = _handle_add(group[0], partition_state)
    elif pattern == "C":
        messages, decision, warnings, policy_error = _handle_cancel(group[0], partition_state)
    elif pattern == "C->A":
        cancel_messages, _, cancel_warnings, policy_error = _handle_cancel(group[0], partition_state)
        if policy_error is None:
            add_messages, _, add_warnings = _handle_add(group[1], partition_state)
            messages = cancel_messages + add_messages
            decision = "emit_replace_as_cancel_add"
            warnings = _join_warnings([cancel_warnings, add_warnings])
            audit_rows = [
                _make_audit_row([group[0]], pattern, decision, cancel_messages, cancel_warnings),
                _make_audit_row([group[1]], pattern, decision, add_messages, add_warnings),
            ]
            return messages, audit_rows, policy_error
        else:
            messages = []
            decision = "replace_cancel_failed_no_emit"
            warnings = cancel_warnings
    elif pattern == "F->C":
        messages, decision, warnings, policy_error = _handle_cross_trade(group, partition_state)
    elif pattern == "T->F->C":
        messages, decision, warnings = _handle_visible_execution(group, partition_state)
    elif pattern == "R":
        partition_state.orders.clear()
        partition_state.initialized = True
        messages = []
        decision = "clear_book_reset_no_emit"
        warnings = ""
    elif pattern == "T" and group[0].side == "N":
        messages = []
        decision = "no_emit_trade_side_unknown"
        warnings = ""
    elif pattern == "T" and group[0].side in {"A", "B"} and is_final_group:
        messages = []
        decision = "no_emit_possible_truncation"
        warnings = "possibly_truncated_at_input_end"
    else:
        messages = []
        decision = "unsupported_pattern_no_emit"
        warnings = ""
    return messages, [_make_audit_row(audit_group, pattern, decision, messages, warnings)], policy_error


def _handle_add(
    row: MboRow,
    partition_state: PartitionState,
) -> tuple[list[LobsterMessage], str, str]:
    _validate_positive_size(row)
    if row.order_id == 0:
        raise ValueError(f"Add row has order_id=0 at line {row.line_no}")
    message = _message_from_row(row, 1)
    partition_state.orders[row.order_id] = OrderState(
        side=row.side,
        price=row.price,
        size=row.size,
    )
    return [message], "emit_add", ""


def _handle_cancel(
    row: MboRow,
    partition_state: PartitionState,
) -> tuple[list[LobsterMessage], str, str, str | None]:
    _validate_positive_size(row)
    partition_orders = partition_state.orders
    old = partition_orders.get(row.order_id)
    warnings = ""
    if old is None:
        decision = "cancel_without_prior_order_state"
        return [], decision, warnings, f"{decision} at line {row.line_no}"
    elif row.size < old.size:
        event_type = 2
        decision = "emit_cancel"
        partition_orders[row.order_id] = OrderState(
            side=old.side,
            price=old.price,
            size=old.size - row.size,
        )
    elif row.size == old.size:
        event_type = 3
        decision = "emit_delete"
        del partition_orders[row.order_id]
    else:
        decision = "cancel_size_exceeds_prior_state"
        return [], decision, warnings, f"{decision} at line {row.line_no}"
    return [_message_from_row(row, event_type)], decision, warnings, None


def _handle_visible_execution(
    group: Sequence[MboRow],
    partition_state: PartitionState,
) -> tuple[list[LobsterMessage], str, str]:
    fill_row = group[1]
    cancel_row = group[2]
    warnings = _visible_execution_warnings(fill_row, cancel_row)
    partition_orders = partition_state.orders
    old = partition_orders.get(cancel_row.order_id)
    if old is not None and cancel_row.size < old.size:
        partition_orders[cancel_row.order_id] = OrderState(
            side=old.side,
            price=old.price,
            size=old.size - cancel_row.size,
        )
    elif old is not None:
        del partition_orders[cancel_row.order_id]
    return [_visible_execution_message(fill_row)], "emit_visible_execution", warnings


def _handle_cross_trade(
    group: Sequence[MboRow],
    partition_state: PartitionState,
) -> tuple[list[LobsterMessage], str, str, str | None]:
    fill_row = group[0]
    cancel_row = group[1]
    _validate_positive_size(fill_row)
    _validate_positive_size(cancel_row)
    warnings = _fill_cancel_consistency_warnings(fill_row, cancel_row)
    policy_error = _reduce_order_state_for_cross(cancel_row, partition_state)
    if policy_error is not None:
        return [], "cross_trade_reduce_failed_no_emit", warnings, policy_error
    return [_message_from_row(cancel_row, 6)], "emit_cross_trade", warnings, None


def _reduce_order_state_for_cross(
    row: MboRow,
    partition_state: PartitionState,
) -> str | None:
    partition_orders = partition_state.orders
    old = partition_orders.get(row.order_id)
    if old is None:
        decision = "cross_trade_without_prior_order_state"
        return f"{decision} at line {row.line_no}"
    if row.size < old.size:
        partition_orders[row.order_id] = OrderState(
            side=old.side,
            price=old.price,
            size=old.size - row.size,
        )
        return None
    if row.size == old.size:
        del partition_orders[row.order_id]
        return None
    decision = "cross_trade_size_exceeds_prior_state"
    return f"{decision} at line {row.line_no}"


def _fill_cancel_consistency_warnings(fill_row: MboRow, cancel_row: MboRow) -> str:
    warnings: list[str] = []
    if fill_row.order_id != cancel_row.order_id:
        warnings.append("fill_cancel_order_id_mismatch")
    if fill_row.side != cancel_row.side:
        warnings.append("fill_cancel_side_mismatch")
    if fill_row.size != cancel_row.size:
        warnings.append("fill_cancel_size_mismatch")
    return _join_warnings(warnings)


def _visible_execution_warnings(fill_row: MboRow, cancel_row: MboRow) -> str:
    warnings: list[str] = []
    if fill_row.order_id != cancel_row.order_id:
        warnings.append("fill_cancel_order_id_mismatch")
    if fill_row.side != cancel_row.side:
        warnings.append("fill_cancel_side_mismatch")
    if fill_row.size != cancel_row.size:
        warnings.append("fill_cancel_size_mismatch")
    if fill_row.price != cancel_row.price:
        warnings.append("execution_price_differs_from_book_price")
    return _join_warnings(warnings)


def _visible_execution_message(fill_row: MboRow) -> LobsterMessage:
    return LobsterMessage(
        time=_seconds_after_midnight(fill_row.ts_event),
        event_type=4,
        order_id=fill_row.order_id,
        size=fill_row.size,
        price=_lobster_price(fill_row),
        direction=_direction(fill_row),
    )


def _message_from_row(row: MboRow, event_type: int) -> LobsterMessage:
    return LobsterMessage(
        time=_seconds_after_midnight(row.ts_event),
        event_type=event_type,
        order_id=row.order_id,
        size=row.size,
        price=_lobster_price(row),
        direction=_direction(row),
    )


def _validate_positive_size(row: MboRow) -> None:
    if row.size <= 0:
        raise ValueError(f"Non-positive size at line {row.line_no}: {row.size}")


def _seconds_after_midnight(ts_event_ns: int) -> str:
    local_ns = ts_event_ns + _eastern_utc_offset_seconds(ts_event_ns) * NANOSECONDS_PER_SECOND
    ns_after_midnight = local_ns % NANOSECONDS_PER_DAY
    seconds = ns_after_midnight // NANOSECONDS_PER_SECOND
    fractional_ns = ns_after_midnight % NANOSECONDS_PER_SECOND
    if fractional_ns == 0:
        return str(seconds)
    fractional = f"{fractional_ns:09d}".rstrip("0")
    return f"{seconds}.{fractional}"


def _eastern_utc_offset_seconds(ts_event_ns: int) -> int:
    dt_utc = datetime.fromtimestamp(
        ts_event_ns // NANOSECONDS_PER_SECOND,
        tz=timezone.utc,
    )
    start = _us_eastern_dst_start_utc(dt_utc.year)
    end = _us_eastern_dst_end_utc(dt_utc.year)
    if start <= dt_utc < end:
        return -4 * 3600
    return -5 * 3600


def _us_eastern_dst_start_utc(year: int) -> datetime:
    second_sunday = _nth_weekday_day(year, 3, weekday=6, n=2)
    return datetime(year, 3, second_sunday, 7, tzinfo=timezone.utc)


def _us_eastern_dst_end_utc(year: int) -> datetime:
    first_sunday = _nth_weekday_day(year, 11, weekday=6, n=1)
    return datetime(year, 11, first_sunday, 6, tzinfo=timezone.utc)


def _nth_weekday_day(year: int, month: int, *, weekday: int, n: int) -> int:
    first_day = datetime(year, month, 1)
    days_until_weekday = (weekday - first_day.weekday()) % 7
    return 1 + days_until_weekday + 7 * (n - 1)


def _lobster_price(row: MboRow) -> int:
    quotient, remainder = divmod(row.price, PRICE_SCALE_DIVISOR)
    if remainder != 0:
        raise ValueError(
            f"Price at line {row.line_no} is not convertible to LOBSTER scale: {row.price}"
        )
    return quotient


def _direction(row: MboRow) -> int:
    if row.side == "B":
        return 1
    if row.side == "A":
        return -1
    raise ValueError(f"Cannot emit LOBSTER direction for side={row.side} at line {row.line_no}")


def _partition_key(row: MboRow) -> tuple[int, int, int]:
    return (row.publisher_id, row.instrument_id, row.channel_id)


def _make_audit_row(
    group: Sequence[MboRow],
    pattern: str,
    decision: str,
    messages: Sequence[LobsterMessage],
    warnings: str,
) -> AuditRow:
    first = group[0]
    return AuditRow(
        input_lines="|".join(str(row.line_no) for row in group),
        publisher_id=first.publisher_id,
        instrument_id=first.instrument_id,
        channel_id=first.channel_id,
        sequence=first.sequence,
        pattern=pattern,
        sides="|".join(row.side for row in group),
        decision=decision,
        emitted_message_rows=len(messages),
        lobster_types="|".join(str(message.event_type) for message in messages),
        lobster_directions="|".join(str(message.direction) for message in messages),
        order_ids="|".join(str(message.order_id) for message in messages),
        warnings=warnings,
    )


def _join_warnings(warnings: Sequence[str]) -> str:
    return "|".join(warning for warning in warnings if warning)


def _write_messages(path: Path, messages: Sequence[LobsterMessage]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        for message in messages:
            writer.writerow(
                [
                    message.time,
                    message.event_type,
                    message.order_id,
                    message.size,
                    message.price,
                    message.direction,
                ]
            )


def _write_audit(path: Path, audit_rows: Sequence[AuditRow]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(AUDIT_HEADER)
        for row in audit_rows:
            writer.writerow(
                [
                    row.input_lines,
                    row.publisher_id,
                    row.instrument_id,
                    row.channel_id,
                    row.sequence,
                    row.pattern,
                    row.sides,
                    row.decision,
                    row.emitted_message_rows,
                    row.lobster_types,
                    row.lobster_directions,
                    row.order_ids,
                    row.warnings,
                ]
            )


def _write_conversion_log(
    path: Path,
    input_path: Path,
    message_path: Path,
    audit_path: Path,
    rows: Sequence[MboRow],
    messages: Sequence[LobsterMessage],
    audit_rows: Sequence[AuditRow],
    audited_groups: int,
) -> None:
    decision_counts = Counter(row.decision for row in audit_rows)
    warning_counts = Counter(
        warning
        for row in audit_rows
        for warning in row.warnings.split("|")
        if warning
    )
    lines = [
        "databento_mbo_to_message_conversion",
        f"input_csv={input_path.resolve()}",
        f"message_csv={message_path.resolve()}",
        f"audit_csv={audit_path.resolve()}",
        f"log_file={path.resolve()}",
        f"input_rows={len(rows)}",
        f"audited_groups={audited_groups}",
        f"audit_rows={len(audit_rows)}",
        f"emitted_message_rows={len(messages)}",
    ]
    lines.extend(_special_case_lines(decision_counts, warning_counts))
    lines.extend(_count_lines("decision", decision_counts))
    lines.extend(_count_lines("warning", warning_counts))
    path.write_text("\n".join(lines) + "\n")


def _special_case_lines(
    decision_counts: Counter,
    warning_counts: Counter,
) -> list[str]:
    counts_by_prefix = {
        "decision": decision_counts,
        "warning": warning_counts,
    }
    lines: list[str] = []
    for prefix, key in SPECIAL_CASE_LOG_KEYS:
        count = counts_by_prefix[prefix][key]
        if count:
            lines.append(f"special_case.{prefix}.{key}={count}")
    return lines


def _count_lines(prefix: str, counts: Counter) -> list[str]:
    return [f"{prefix}.{key}={counts[key]}" for key in sorted(counts)]
