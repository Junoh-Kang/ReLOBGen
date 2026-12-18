"""Build a verified rollout start state from one resting-order snapshot."""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from relobgen.inference.alphatrade.orderbook import get_sim_from_resting_orders
from relobgen.inference.types import RolloutStartState
from relobgen.tokenization.decoding import semantic_message_from_raw
from relobgen.tokenization.encoding import Message_Tokenizer
from relobgen.tokenization.message_codec import decode_model_message
from relobgen.tokenization.message_schema import RAW_MESSAGE_LENGTH


def semantic_history_from_context(
    encoded_messages: jax.Array,
    raw_messages: jax.Array,
    encoder: Mapping[str, Any],
    *,
    token_config,
):
    """Build the baseline's rolling semantic history once per start window."""
    encoded_rows = encoded_messages.reshape((-1, Message_Tokenizer.MSG_LEN))
    raw_rows = raw_messages.reshape((-1, RAW_MESSAGE_LENGTH))
    if encoded_rows.shape[0] != raw_rows.shape[0]:
        raise ValueError("encoded and raw realization history must be row-aligned")
    history = []
    for encoded_row, raw_row in zip(encoded_rows, raw_rows):
        decoded = decode_model_message(encoded_row, encoder, token_config)
        raw = semantic_message_from_raw(raw_row)
        history.append(
            decoded.with_updates(
                order_id=raw.order_id,
                absolute_price=raw.absolute_price,
            )
        )
    return tuple(history)


def initialize_start_state(
    *,
    message_context: jax.Array,
    book_context: jax.Array,
    raw_message_context: jax.Array,
    resting_orders: np.ndarray,
    simulator_capacity: int,
    rollout_l2_levels: int,
    expected_initial_l2: np.ndarray | jax.Array,
    baseline_init: bool = False,
    snapshot_book_index: int | None = None,
    encoder: Mapping[str, Any],
    token_config,
) -> tuple[RolloutStartState, jax.Array]:
    """Initialize AlphaTrade, verify its boundary, and build rollout state."""
    simulator = get_sim_from_resting_orders(
        resting_orders,
        minimum_capacity=simulator_capacity,
        aggregate_as_init=baseline_init,
    )
    initial_l2 = simulator.get_L2_state(rollout_l2_levels)
    if not np.array_equal(np.asarray(initial_l2), np.asarray(expected_initial_l2)):
        suffix = (
            f" at index {snapshot_book_index}"
            if snapshot_book_index is not None
            else ""
        )
        raise ValueError(
            "resting-order boundary L2 does not match the final conditioning "
            f"book row{suffix}"
        )
    return (
        RolloutStartState(
            message_context=jnp.asarray(message_context),
            book_context=jnp.asarray(book_context),
            raw_message_context=jnp.asarray(raw_message_context),
            simulator=simulator,
            semantic_history=semantic_history_from_context(
                jnp.asarray(message_context)[Message_Tokenizer.MSG_LEN :],
                jnp.asarray(raw_message_context)[1:],
                encoder,
                token_config=token_config,
            ),
        ),
        initial_l2,
    )
