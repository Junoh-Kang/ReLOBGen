"""Configuration for the model-facing message representation."""

from __future__ import annotations

from dataclasses import dataclass

from relobgen.tokenization.message_factorization import MESSAGE_FACTORIZATIONS


@dataclass(frozen=True)
class TokenConfig:
    factorization: str

    def __post_init__(self) -> None:
        if self.factorization not in MESSAGE_FACTORIZATIONS:
            raise ValueError(f"unknown token factorization={self.factorization!r}")
