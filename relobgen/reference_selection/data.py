"""Snapshot-aligned boundaries for reference-selection head training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import jax.numpy as jnp
import numpy as np

from relobgen.configs.data import DataConfig
from relobgen.configs.token import TokenConfig
from relobgen.data.book_representation import (
    RAW_L2,
    RAW_L2_WIDTH,
    prepare_model_book,
    reference_price_from_best_quotes,
)
from relobgen.data.processed_messages import validate_processed_messages
from relobgen.data.resting_order_snapshots import RestingOrderSnapshots
from relobgen.data.selection import DateSplit, select_date_splits
from relobgen.reference_selection.eligibility import (
    RestingOrderBatch,
    eligible_reference_set,
)
from relobgen.reference_selection.models import encode_score_reference_tokens
from relobgen.tokenization.encoding_numpy import Vocab, encode_processed_messages
from relobgen.tokenization.message_factorization import REFERENCE_FIRST


CONTEXT_MESSAGES = 500
ANCHOR_COUNT = CONTEXT_MESSAGES - 1
VALIDATION_BOUNDARY_COUNT = 1_024


@dataclass(frozen=True)
class ReferenceSelectionBoundary:
    """One ``snapshot[t] = O_t`` target for semantic message ``M_{t+1}``."""

    message_file: Path
    book_file: Path
    snapshot_file: Path
    snapshot_index: int
    event_type: int
    direction: int
    target_live_order_id: int
    candidate_count: int
    eligible_level_limit: int

    @property
    def identity(self) -> dict[str, object]:
        return {
            "message_file": self.message_file.name,
            "snapshot_index": self.snapshot_index,
            "target_message_index": self.snapshot_index + 1,
            "event_type": self.event_type,
            "target_live_order_id": self.target_live_order_id,
        }


@dataclass(frozen=True)
class BoundaryBatch:
    """One boundary expanded into independently scored anchor examples."""

    message_input: np.ndarray
    book_input: np.ndarray
    anchor_mid_prices: np.ndarray
    delta_mid_ticks: np.ndarray
    candidate_tokens: np.ndarray
    candidate_mask: np.ndarray
    labels: np.ndarray
    event_type: int
    candidate_count: int


@dataclass(frozen=True)
class ValidationBoundaries:
    boundaries: tuple[ReferenceSelectionBoundary, ...]
    full_event_counts: dict[str, int]
    identity_digest: str


class BoundaryMaterializer:
    """Bounded one-file snapshot reader cache for grouped boundary access."""

    def __init__(self) -> None:
        self._snapshot_file: Optional[Path] = None
        self._snapshots: Optional[RestingOrderSnapshots] = None
        self._message_file: Optional[Path] = None
        self._book_file: Optional[Path] = None
        self._messages: Optional[np.ndarray] = None
        self._books: Optional[np.ndarray] = None

    def materialize(
        self,
        boundary: ReferenceSelectionBoundary,
        *,
        token_config: TokenConfig,
        book_grid_levels: int | None,
        tick_size: int,
        anchor_positions: np.ndarray,
        candidate_chunk_size: int = 512,
    ) -> "BoundaryBatch":
        if self._snapshot_file != boundary.snapshot_file:
            self._snapshot_file = boundary.snapshot_file
            self._snapshots = RestingOrderSnapshots(boundary.snapshot_file)
        if self._message_file != boundary.message_file:
            self._message_file = boundary.message_file
            self._messages = np.load(
                boundary.message_file, mmap_mode="r", allow_pickle=False
            )
        if self._book_file != boundary.book_file:
            self._book_file = boundary.book_file
            self._books = np.load(boundary.book_file, mmap_mode="r", allow_pickle=False)
        assert self._snapshots is not None
        assert self._messages is not None
        assert self._books is not None
        return materialize_boundary_batch(
            boundary,
            token_config=token_config,
            book_grid_levels=book_grid_levels,
            tick_size=tick_size,
            anchor_positions=anchor_positions,
            candidate_chunk_size=candidate_chunk_size,
            snapshots=self._snapshots,
            messages=self._messages,
            books=self._books,
        )


def collect_validation_candidates(
    data_config: DataConfig,
    *,
    eligible_level_limit: int,
) -> list[ReferenceSelectionBoundary]:
    """Collect only the fixed validation population before training starts."""
    split = _select_reference_splits(data_config).val
    return list(_iter_split_boundaries(split, data_config, eligible_level_limit))


def iter_training_boundaries(
    data_config: DataConfig,
    *,
    eligible_level_limit: int,
    seed: int,
    epoch_index: int,
) -> Iterator[ReferenceSelectionBoundary]:
    """Filter and yield one shuffled file-local training epoch lazily."""
    split = _select_reference_splits(data_config).train
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch_index]))
    yield from _iter_split_boundaries(
        split,
        data_config,
        eligible_level_limit,
        rng=rng,
    )


def select_validation_boundaries(
    boundaries: Sequence[ReferenceSelectionBoundary],
    *,
    validation_seed: int,
) -> ValidationBoundaries:
    """Keep every eligible cancel and a seed-fixed delete sample to 1,024 rows."""
    cancel = [boundary for boundary in boundaries if boundary.event_type == 2]
    delete = [boundary for boundary in boundaries if boundary.event_type == 3]
    required_delete = VALIDATION_BOUNDARY_COUNT - len(cancel)
    if required_delete < 0:
        raise ValueError("eligible validation cancel boundaries exceed 1024")
    if len(delete) < required_delete:
        raise ValueError(
            "eligible validation delete boundaries are insufficient for 1024 boundaries"
        )
    rng = np.random.default_rng(validation_seed)
    selected_delete = [delete[index] for index in rng.permutation(len(delete))[:required_delete]]
    selected = tuple(sorted([*cancel, *selected_delete], key=_boundary_sort_key))
    digest = _identity_digest(boundary.identity for boundary in selected)
    return ValidationBoundaries(
        boundaries=selected,
        full_event_counts={"cancel": len(cancel), "delete": len(delete)},
        identity_digest=digest,
    )


def deterministic_anchor_positions(
    boundary: ReferenceSelectionBoundary,
    *,
    seed: int,
    epoch_index: int,
    bsz: int,
) -> np.ndarray:
    """Sample fixed unique anchor positions from ``book_window[1:]``."""
    if bsz <= 0 or bsz > ANCHOR_COUNT:
        raise ValueError(f"bsz must be between 1 and {ANCHOR_COUNT}")
    identity_seed = int(_identity_digest([boundary.identity])[:16], 16)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch_index, identity_seed]))
    return rng.choice(ANCHOR_COUNT, size=bsz, replace=False).astype(np.int64)


def materialize_boundary_batch(
    boundary: ReferenceSelectionBoundary,
    *,
    token_config: TokenConfig,
    book_grid_levels: int | None,
    tick_size: int,
    anchor_positions: np.ndarray,
    candidate_chunk_size: int = 512,
    snapshots: Optional[RestingOrderSnapshots] = None,
    messages: Optional[np.ndarray] = None,
    books: Optional[np.ndarray] = None,
) -> BoundaryBatch:
    """Build masked context and per-anchor candidate score tokens for one boundary.

    ``book_grid_levels=None`` is a message-only backbone: the raw book still
    supplies anchor mids, and the model-facing book input is empty.
    """
    if token_config.factorization != REFERENCE_FIRST:
        raise ValueError("reference-selection training requires reference_first tokens")
    positions = np.asarray(anchor_positions, dtype=np.int64)
    if positions.ndim != 1 or len(positions) == 0:
        raise ValueError("anchor_positions must be a non-empty vector")
    if np.any(positions < 0) or np.any(positions >= ANCHOR_COUNT):
        raise ValueError("anchor_positions must index book_window[1:]")
    if candidate_chunk_size <= 0:
        raise ValueError("candidate_chunk_size must be positive")

    messages = (
        np.load(boundary.message_file, mmap_mode="r", allow_pickle=False)
        if messages is None
        else messages
    )
    books = (
        np.load(boundary.book_file, mmap_mode="r", allow_pickle=False)
        if books is None
        else books
    )
    start = boundary.snapshot_index - ANCHOR_COUNT
    end = boundary.snapshot_index + 1
    message_window = np.asarray(messages[start:end])
    book_window = np.asarray(books[start:end])
    if message_window.shape != (CONTEXT_MESSAGES, 14):
        raise ValueError("boundary message window must have shape (500, 14)")
    if book_window.shape != (CONTEXT_MESSAGES, RAW_L2_WIDTH):
        raise ValueError("boundary book window must have 500 raw-L2 rows")

    encoded = encode_processed_messages(
        message_window,
        Vocab().ENCODING,
        token_config,
    )
    encoded[-1, 2:] = Vocab.HIDDEN_TOK
    current_mid = _mid_price(book_window[-1], tick_size=tick_size)
    all_anchor_mids = np.asarray(
        [_mid_price(row, tick_size=tick_size) for row in book_window[1:]],
        dtype=np.int32,
    )
    anchor_mids = all_anchor_mids[positions]
    candidate_rows, label = _eligible_candidate_rows(
        boundary,
        snapshots=snapshots,
    )
    if len(candidate_rows) != boundary.candidate_count:
        raise ValueError("eligible reference candidates changed after boundary collection")
    candidate_tokens = encode_score_reference_tokens(
        jnp.asarray(candidate_rows[None, :, 2]),
        jnp.asarray(candidate_rows[None, :, 3]),
        jnp.asarray(candidate_rows[None, :, 4]),
        jnp.asarray(candidate_rows[None, :, 5]),
        anchor_mid_price=jnp.asarray(anchor_mids[:, None]),
        tick_size=tick_size,
        encoding=Vocab().ENCODING,
    )
    padded_candidate_count = (
        (len(candidate_rows) + candidate_chunk_size - 1) // candidate_chunk_size
    ) * candidate_chunk_size
    padded_tokens = np.zeros(
        (len(positions), padded_candidate_count, candidate_tokens.shape[-1]),
        dtype=np.int32,
    )
    padded_tokens[:, : len(candidate_rows)] = np.asarray(candidate_tokens)
    candidate_mask = np.zeros((len(positions), padded_candidate_count), dtype=bool)
    candidate_mask[:, : len(candidate_rows)] = True
    return BoundaryBatch(
        message_input=encoded.reshape(-1).astype(np.int32, copy=False),
        book_input=(
            np.zeros((CONTEXT_MESSAGES, 0), dtype=np.float32)
            if book_grid_levels is None
            else np.asarray(
                prepare_model_book(
                    book_window,
                    book_grid_levels=book_grid_levels,
                    tick_size=tick_size,
                ),
                dtype=np.float32,
            )
        ),
        anchor_mid_prices=anchor_mids,
        delta_mid_ticks=((current_mid - anchor_mids) / tick_size).astype(np.float32),
        candidate_tokens=padded_tokens,
        candidate_mask=candidate_mask,
        labels=np.full(len(positions), label, dtype=np.int32),
        event_type=boundary.event_type,
        candidate_count=len(candidate_rows),
    )


def _iter_split_boundaries(
    split: DateSplit,
    data_config: DataConfig,
    eligible_level_limit: int,
    *,
    rng: Optional[np.random.Generator] = None,
) -> Iterator[ReferenceSelectionBoundary]:
    if split.book_paths is None:
        raise FileNotFoundError("processed book artifacts are required")
    file_pairs = list(zip(split.message_paths, split.book_paths))
    if rng is not None:
        rng.shuffle(file_pairs)
    for message_file, book_file in file_pairs:
        snapshot_file = _snapshot_path(message_file)
        if not snapshot_file.is_file():
            raise FileNotFoundError(
                f"missing resting-order snapshot artifact: {snapshot_file}"
            )
        messages = validate_processed_messages(
            np.load(message_file, mmap_mode="r", allow_pickle=False)
        )
        books = np.load(book_file, mmap_mode="r", allow_pickle=False)
        if books.ndim != 2 or books.shape != (len(messages) + 1, RAW_L2_WIDTH):
            raise ValueError(
                "raw-L2 book artifacts must contain exactly one post-message row "
                "more than processed messages"
            )
        snapshots = RestingOrderSnapshots(snapshot_file)
        if snapshots.depth < eligible_level_limit:
            raise ValueError(
                "resting-order snapshot depth does not cover eligible_level_limit"
            )
        first_snapshot_index = (
            (ANCHOR_COUNT + snapshots.stride - 1) // snapshots.stride
        ) * snapshots.stride
        snapshot_indices = np.arange(
            first_snapshot_index,
            len(messages),
            snapshots.stride,
            dtype=np.int64,
        )
        if rng is not None:
            rng.shuffle(snapshot_indices)
        for snapshot_index_value in snapshot_indices:
            snapshot_index = int(snapshot_index_value)
            event_type = int(messages[snapshot_index, 1])
            if event_type not in (2, 3):
                continue
            if not _window_in_market_hours(
                messages[snapshot_index - ANCHOR_COUNT : snapshot_index + 1],
                data_config,
            ):
                continue
            direction = int(messages[snapshot_index, 2])
            target_live_order_id = int(messages[snapshot_index, 0])
            rows, label = _eligible_rows_from_snapshot(
                np.asarray(snapshots[snapshot_index]),
                event_type=event_type,
                direction=direction,
                target_live_order_id=target_live_order_id,
                eligible_level_limit=eligible_level_limit,
            )
            if label is None:
                continue
            if len(rows) < 2:
                continue
            yield ReferenceSelectionBoundary(
                message_file=message_file,
                book_file=book_file,
                snapshot_file=snapshot_file,
                snapshot_index=snapshot_index,
                event_type=event_type,
                direction=direction,
                target_live_order_id=target_live_order_id,
                candidate_count=len(rows),
                eligible_level_limit=eligible_level_limit,
            )


def _eligible_candidate_rows(
    boundary: ReferenceSelectionBoundary,
    *,
    snapshots: Optional[RestingOrderSnapshots] = None,
) -> tuple[np.ndarray, int]:
    snapshots = (
        RestingOrderSnapshots(boundary.snapshot_file)
        if snapshots is None
        else snapshots
    )
    rows, label = _eligible_rows_from_snapshot(
        np.asarray(snapshots[boundary.snapshot_index]),
        event_type=boundary.event_type,
        direction=boundary.direction,
        target_live_order_id=boundary.target_live_order_id,
        eligible_level_limit=boundary.eligible_level_limit,
    )
    if label is None:
        raise ValueError("target reference is no longer exactly one eligible live order")
    return rows, label


def _eligible_rows_from_snapshot(
    snapshot_rows: np.ndarray,
    *,
    event_type: int,
    direction: int,
    target_live_order_id: int,
    eligible_level_limit: Optional[int],
) -> tuple[np.ndarray, Optional[int]]:
    side = direction * 2 - 1
    rows = np.asarray(snapshot_rows)[np.asarray(snapshot_rows)[:, 1] == side]
    if len(rows) == 0:
        return rows, None
    if event_type not in (2, 3):
        raise ValueError("reference-selection training supports cancel/delete only")
    eligible = eligible_reference_set(
        RestingOrderBatch(
            absolute_price=rows[:, 2],
            remaining_size=rows[:, 3],
            live_order_id=rows[:, 0],
            time_s=rows[:, 4],
            time_ns=rows[:, 5],
            is_individual=np.ones(len(rows), dtype=bool),
        ),
        event_type=event_type,
        direction=direction,
        mid_price=0,
        tick_size=1,
        eligible_level_limit=eligible_level_limit,
    )
    mask = np.asarray(eligible.mask, dtype=bool)
    selected = rows[mask]
    target_indices = np.flatnonzero(selected[:, 0] == target_live_order_id)
    if len(target_indices) != 1:
        return selected, None
    return selected, int(target_indices[0])


def _select_reference_splits(data_config: DataConfig):
    if data_config.book_representation != RAW_L2:
        raise ValueError("reference-selection training requires raw_l2 backbone data")
    root = Path(data_config.dir_name)
    message_paths = sorted(root.glob("*_message_proc.npy"))
    book_paths = sorted(root.glob("*_orderbook_10_proc.npy"))
    if not message_paths or not book_paths:
        raise FileNotFoundError("processed message and book artifacts are required")
    return select_date_splits(
        message_paths,
        book_paths,
        train_date_from=data_config.train_date_from,
        train_date_to=data_config.train_date_to,
        train_days=data_config.train_days,
        val_date_from=data_config.val_date_from,
        val_date_to=data_config.val_date_to,
        val_days=data_config.val_days,
    )


def _snapshot_path(message_file: Path) -> Path:
    suffix = "_message_proc.npy"
    if not message_file.name.endswith(suffix):
        raise ValueError(f"cannot derive resting-order snapshot from {message_file}")
    return message_file.with_name(message_file.name[: -len(suffix)] + "_resting_orders.npz")


def _window_in_market_hours(
    message_window: np.ndarray,
    data_config: DataConfig,
) -> bool:
    time_s = np.asarray(message_window)[:, 8]
    return bool(
        np.all(time_s >= data_config.market_start_s)
        and np.all(time_s < data_config.market_end_s)
    )


def _mid_price(book_row: np.ndarray, *, tick_size: int) -> int:
    return int(reference_price_from_best_quotes(book_row[1], book_row[3], tick_size=tick_size))


def _boundary_sort_key(boundary: ReferenceSelectionBoundary) -> tuple[str, int]:
    return boundary.message_file.name, boundary.snapshot_index


def _identity_digest(identities: Iterable[dict[str, object]]) -> str:
    payload = json.dumps(list(identities), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
