"""Configuration for a processed-message dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from relobgen.data.processed_messages import (
    LIVE_ORDER_PREPROCESSING_MODE,
    ORIGINAL_LOBS5_PREPROCESSING_MODE,
)


MESSAGE_PREPROCESSING_MODES = (
    ORIGINAL_LOBS5_PREPROCESSING_MODE,
    LIVE_ORDER_PREPROCESSING_MODE,
)


@dataclass(frozen=True)
class DataConfig:
    dir_name: Path
    dataset: str
    message_preprocessing: str
    book_representation: str
    book_width: int
    tick_size: int
    train_date_from: str
    train_date_to: str
    train_days: int
    val_date_from: str
    val_date_to: str
    val_days: int
    market_start_s: int
    market_end_s: int
    max_sequences_per_file: int | None

    def __post_init__(self) -> None:
        if self.message_preprocessing not in MESSAGE_PREPROCESSING_MODES:
            raise ValueError(
                "unknown message_preprocessing="
                f"{self.message_preprocessing!r}"
            )
