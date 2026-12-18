"""Construction, validation, and provenance for processed LOBS5 messages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from relobgen.data.book_representation import reference_price_from_best_quotes
from relobgen.tokenization.message_schema import (
    RAW_MESSAGE_FIELD_NAMES,
    RAW_MESSAGE_LENGTH,
)


NA_VALUE = -9999
SIZE_CAP = 9999
TICK_SIZE = 100
LIVE_ORDER_DATASET_STAGE = "LOBS5_LIVE_ORDER"
LIVE_ORDER_TEST_DATASET_STAGE = "LOBS5_LIVE_ORDER_TEST"
BASELINE_DATASET_STAGE = "LOBS5_BASELINE"
LIVE_ORDER_PREPROCESSING_MODE = "live_order"
ORIGINAL_LOBS5_PREPROCESSING_MODE = "original_lobs5"
PROCESSED_MESSAGE_COLUMNS = RAW_MESSAGE_FIELD_NAMES
REFERENCE_FEATURE_COLUMNS = (
    "price_ref",
    "size_ref",
    "time_s_ref",
    "time_ns_ref",
)


@dataclass(frozen=True)
class ProcessedDatasetProvenance:
    """Resolved preprocessing identity for one compatible set of message files."""

    dataset_stage: str | None
    message_preprocessing: str | None


def validate_processed_messages(messages: np.ndarray) -> np.ndarray:
    """Validate the numeric 14-column interface consumed by token encoding."""
    values = np.asarray(messages)
    if values.ndim != 2:
        raise ValueError("processed message arrays must be two-dimensional")
    if values.shape[1] != RAW_MESSAGE_LENGTH:
        raise ValueError(
            "processed message arrays must contain "
            f"{RAW_MESSAGE_LENGTH} columns, got {values.shape[1]}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(
            "processed message arrays must use an integer dtype, "
            f"got {values.dtype}"
        )
    return values


def preprocess_lobster_messages(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    *,
    allowed_event_types: Sequence[int] = (1, 2, 3, 4),
    reference_features: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Construct one validated processed-message array from aligned raw inputs."""
    messages = messages.loc[messages.event_type.isin(allowed_event_types)].copy()
    book = book.loc[messages.index]
    if reference_features is not None:
        reference_features = reference_features.loc[messages.index]

    messages.insert(
        loc=1,
        column="delta_t_ns",
        value=messages["time"].diff().fillna(0),
    )
    messages.insert(
        loc=1,
        column="delta_t_s",
        value=messages.delta_t_ns.astype(int),
    )
    messages.delta_t_ns = ((messages.delta_t_ns % 1) * 1_000_000_000).astype(int)

    messages.insert(0, "time_s", messages.time.astype(int))
    messages.rename(columns={"time": "time_ns"}, inplace=True)
    messages.time_ns = ((messages.time_ns % 1) * 1_000_000_000).astype(int)

    messages.loc[messages["size"] > SIZE_CAP, "size"] = SIZE_CAP
    messages["size"] = messages["size"].astype(int)

    messages["absolute_price"] = messages.price
    price_reference = reference_price_from_best_quotes(
        book.iloc[:, 0],
        book.iloc[:, 2],
        tick_size=TICK_SIZE,
    ).shift()
    messages.price = _preprocess_prices(
        messages.price,
        price_reference,
        lower_trunc=-99_900,
        upper_trunc=99_900,
    )
    messages = messages.iloc[1:]
    if reference_features is not None:
        reference_features = reference_features.loc[messages.index].copy()
        reference_features.price_ref = reference_features.price_ref.astype(np.int64)
        applicable_price_references = reference_features.price_ref.ne(NA_VALUE)
        if applicable_price_references.any():
            reference_price_indices = reference_features.index[
                applicable_price_references
            ]
            relative_price_references = _preprocess_prices(
                reference_features.loc[applicable_price_references, "price_ref"],
                price_reference.loc[reference_price_indices],
                lower_trunc=-99_900,
                upper_trunc=99_900,
            ).astype(np.int64)
            reference_features.loc[applicable_price_references, "price_ref"] = (
                relative_price_references.to_numpy(copy=False)
            )
    messages.price = messages.price.astype(int)
    messages.direction = ((messages.direction + 1) / 2).astype(int)

    messages = messages[
        [
            "order_id",
            "event_type",
            "direction",
            "absolute_price",
            "price",
            "size",
            "delta_t_s",
            "delta_t_ns",
            "time_s",
            "time_ns",
        ]
    ]
    if reference_features is None:
        messages = _add_original_reference_features(
            messages,
            fields=("price", "size", "time_s", "time_ns"),
        )
    else:
        if tuple(reference_features.columns) != REFERENCE_FEATURE_COLUMNS:
            required = ", ".join(REFERENCE_FEATURE_COLUMNS)
            raise ValueError(f"reference_features must contain columns {required}")
        messages[list(REFERENCE_FEATURE_COLUMNS)] = reference_features

    if len(messages) + 1 != len(book):
        raise ValueError("processed messages and book states do not align")
    return validate_processed_messages(messages.to_numpy())


def resolve_dataset_provenance(
    message_files: Sequence[str | Path],
) -> ProcessedDatasetProvenance:
    """Resolve canonical preprocessing provenance shared by a message-file set."""
    roots = {Path(path).parent.resolve() for path in message_files}
    if len(roots) != 1:
        return ProcessedDatasetProvenance(None, None)
    root = roots.pop()
    dataset_stage = root.parent.name
    if dataset_stage == BASELINE_DATASET_STAGE:
        return ProcessedDatasetProvenance(
            dataset_stage,
            ORIGINAL_LOBS5_PREPROCESSING_MODE,
        )
    if dataset_stage not in (
        LIVE_ORDER_DATASET_STAGE,
        LIVE_ORDER_TEST_DATASET_STAGE,
    ):
        return ProcessedDatasetProvenance(None, None)

    return ProcessedDatasetProvenance(
        dataset_stage,
        LIVE_ORDER_PREPROCESSING_MODE,
    )


def _preprocess_prices(
    prices: pd.Series,
    references: pd.Series,
    *,
    lower_trunc: int,
    upper_trunc: int,
) -> pd.Series:
    relative = prices - references
    upper_changed = 100 * len(relative.loc[relative > upper_trunc]) / len(relative)
    print(f"truncating {upper_changed:.4f}% of prices > {upper_trunc}")
    relative.loc[relative > upper_trunc] = upper_trunc
    lower_changed = 100 * len(relative.loc[relative < lower_trunc]) / len(relative)
    print(f"truncating {lower_changed:.4f}% of prices < {lower_trunc}")
    relative.loc[relative < lower_trunc] = lower_trunc
    return relative / TICK_SIZE


def _add_original_reference_features(
    messages: pd.DataFrame,
    *,
    fields: Sequence[str],
    modification_types: set[int] = {2, 3, 4},
) -> pd.DataFrame:
    changes = pd.merge(
        messages.loc[messages.event_type.isin(modification_types)].reset_index(),
        messages.loc[messages.event_type == 1, ["order_id", *fields]],
        how="left",
        on="order_id",
        suffixes=("", "_ref"),
    ).set_index("index")
    reference_columns = [f"{field}_ref" for field in fields]
    messages[reference_columns] = NA_VALUE
    messages.loc[changes.index] = changes
    messages[reference_columns] = messages[reference_columns].fillna(NA_VALUE).astype(int)
    return messages
