"""Public adapters at the processed-message/model-token boundary."""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp

from relobgen.configs.token import TokenConfig
from relobgen.tokenization.decoding import SemanticMessage, decode_message
from relobgen.tokenization.encoding import encode_message
from relobgen.tokenization.encoding_numpy import encode_processed_messages
from relobgen.tokenization.message_factorization import (
    to_external_order,
    to_model_order,
)


def encode_model_message(
    message: SemanticMessage,
    encoding: Mapping[str, Any],
    token_config: TokenConfig,
) -> jax.Array:
    """Encode one semantic message into configured model-native token order."""
    external_tokens = encode_message(message, encoding)
    return jnp.asarray(to_model_order(external_tokens, token_config.factorization))


def decode_model_message(
    model_tokens: Any,
    encoding: Mapping[str, Any],
    token_config: TokenConfig,
) -> SemanticMessage:
    """Decode model-native tokens without restoring omitted raw-only fields.

    ``order_id`` and ``absolute_price`` are not part of the external 22-token
    representation. The returned semantic message therefore carries the
    not-applicable sentinel for both; callers with aligned persisted rows must
    restore them from those rows when needed.
    """
    external_tokens = to_external_order(model_tokens, token_config.factorization)
    return decode_message(external_tokens, encoding)
