"""Lossless conversion between encoded tokens and semantic LOBS5 messages."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np

from relobgen.tokenization import encoding as token_encoding
from relobgen.tokenization.message_schema import (
    RAW_MESSAGE_FIELD_NAMES,
    RAW_MESSAGE_LENGTH,
)


@dataclass(frozen=True)
class SemanticMessage:
    """Human-readable fields carried across decoding, realization, and replay."""

    order_id: int
    event_type: int
    direction: int
    absolute_price: int
    price: int
    size: int
    delta_t_s: int
    delta_t_ns: int
    time_s: int
    time_ns: int
    price_ref: int
    size_ref: int
    time_s_ref: int
    time_ns_ref: int

    def with_updates(self, **changes: int) -> "SemanticMessage":
        return replace(self, **changes)

    def to_raw_array(self) -> jnp.ndarray:
        return jnp.asarray(
            [getattr(self, name) for name in RAW_MESSAGE_FIELD_NAMES],
            dtype=jnp.int32,
        )


def semantic_message_from_raw(raw_message: Any) -> SemanticMessage:
    """Convert the established 14-value raw representation without policy."""
    values = np.asarray(raw_message).reshape(-1)
    if values.shape != (RAW_MESSAGE_LENGTH,):
        raise ValueError(
            f"raw message must have shape ({RAW_MESSAGE_LENGTH},), got {values.shape}"
        )
    return SemanticMessage(
        **{
            name: int(value)
            for name, value in zip(RAW_MESSAGE_FIELD_NAMES, values)
        }
    )


def decode_message(encoded_message: Any, encoding: Mapping[str, Any]) -> SemanticMessage:
    """Decode one external-order 22-token message without correction or validation."""
    raw_message = token_encoding.decode_msg(jnp.asarray(encoded_message), encoding)
    return semantic_message_from_raw(raw_message)
