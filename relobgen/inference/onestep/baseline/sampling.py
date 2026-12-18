"""Baseline one-candidate sampling without reference injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import jax
import jax.numpy as jnp

import relobgen.tokenization.encoding as encoding
from relobgen.configs.token import TokenConfig
from relobgen.inference.onestep.add_fields import resolve_add_reference_fields
from relobgen.inference.onestep.token_sampling import (
    add_times,
    append_hidden_message,
    fill_masked_tokens,
    filter_valid_logits,
    mask_last_message_token,
    next_token_reader,
)
from relobgen.inference.types import RolloutStepState
from relobgen.tokenization.constraints import field_syntax_valid_masks
from relobgen.tokenization.encoding import Message_Tokenizer
from relobgen.tokenization.message_factorization import (
    REFERENCE_FIRST,
    REFERENCE_LAST,
    external_positions_in_model_order,
    model_field_slices,
    to_external_order,
)
from relobgen.tokenization.message_schema import RAW_MESSAGE_INDEX, REFERENCE_FIELD_NAMES


@dataclass(frozen=True)
class SamplingResult:
    encoded_message: jax.Array
    next_rng: jax.Array


def _inject_reference_tokens(
    working_context: jax.Array,
    *,
    last_start: int,
    reference,
    encoder: Mapping[str, Any],
    message_factorization: str,
) -> jax.Array:
    raw = jnp.full((len(RAW_MESSAGE_INDEX),), encoding.NA_VAL, dtype=jnp.int32)
    for field, value in (
        ("price_ref", reference.price_ref),
        ("size_ref", reference.size_ref),
        ("time_s_ref", reference.time_s_ref),
        ("time_ns_ref", reference.time_ns_ref),
    ):
        raw = raw.at[RAW_MESSAGE_INDEX[field]].set(value)
    external_tokens = encoding.encode_msg(raw, encoder)
    positions = jnp.asarray(external_positions_in_model_order(message_factorization))
    model_tokens = jnp.take(external_tokens, positions)
    for field in REFERENCE_FIELD_NAMES:
        token_slice = model_field_slices(message_factorization)[field]
        working_context = working_context.at[
            last_start + token_slice.start : last_start + token_slice.stop
        ].set(model_tokens[token_slice])
    return working_context


def previous_message_time(
    message_context: jax.Array,
    encoder: Mapping[str, Any],
    message_factorization: str,
) -> tuple[jax.Array, jax.Array]:
    """Decode the absolute time of the last message in ``message_context``."""
    message_length = Message_Tokenizer.MSG_LEN
    previous_external = jnp.asarray(
        to_external_order(message_context[-message_length:], message_factorization)
    )
    return encoding.decode_time(
        previous_external[
            model_field_slices(REFERENCE_LAST)["time_s"].start :
            model_field_slices(REFERENCE_LAST)["time_ns"].stop
        ],
        encoder,
    )


def absolute_time_tokens(
    delta_t_s_tokens: jax.Array,
    delta_t_ns_tokens: jax.Array,
    previous_time_s: jax.Array,
    previous_time_ns: jax.Array,
    encoder: Mapping[str, Any],
) -> jax.Array:
    """Encode previous time plus the sampled delta as absolute-time tokens."""
    delta_t_s = encoding.combine_field(
        encoding.decode(delta_t_s_tokens, *encoder["time"]), 3
    )
    delta_t_ns = encoding.combine_field(
        encoding.decode(delta_t_ns_tokens, *encoder["time"]), 3
    )
    time_s, time_ns = add_times(
        previous_time_s,
        previous_time_ns,
        delta_t_s,
        delta_t_ns,
    )
    return jnp.hstack(
        [
            encoding.encode(encoding.split_field(time_s, 2, 3), *encoder["time"]),
            encoding.encode(encoding.split_field(time_ns, 3, 3), *encoder["time"]),
        ]
    )


def sample_candidate(
    message_context: jax.Array,
    book_context: jax.Array,
    train_state: Any,
    model: Any,
    batchnorm: bool,
    encoder: Mapping[str, Any],
    rng: jax.Array,
    *,
    sample_top_n: int = -1,
    token_config: TokenConfig,
    reference_state: RolloutStepState | None = None,
) -> SamplingResult:
    """Sample one baseline candidate without mutating simulator state."""
    message_factorization = token_config.factorization
    if message_factorization not in (REFERENCE_FIRST, REFERENCE_LAST):
        raise ValueError(
            f"unsupported message_factorization: {message_factorization!r}"
        )
    if message_factorization == REFERENCE_FIRST and reference_state is None:
        raise ValueError("reference_first inference requires pre-message state")
    if message_context.ndim != 1 or message_context.shape[0] < Message_Tokenizer.MSG_LEN:
        raise ValueError("message_context must be a flat sequence containing one message")

    message_length = Message_Tokenizer.MSG_LEN
    last_start = message_context.shape[0] - message_length
    field_slices = model_field_slices(message_factorization)
    time_s_slice = field_slices["time_s"]
    time_ns_slice = field_slices["time_ns"]
    delta_t_s_slice = field_slices["delta_t_s"]
    delta_t_ns_slice = field_slices["delta_t_ns"]
    absolute_time_start = time_s_slice.start
    absolute_time_stop = time_ns_slice.stop
    previous_time_s, previous_time_ns = previous_message_time(
        message_context, encoder, message_factorization
    )
    working_context = append_hidden_message(message_context.copy())
    valid_masks = jnp.take(
        field_syntax_valid_masks(),
        jnp.asarray(external_positions_in_model_order(message_factorization)),
        axis=0,
    )
    vocab_size = valid_masks.shape[-1]
    reader = next_token_reader(
        train_state,
        model,
        batchnorm,
        working_context,
        book_context,
        last_start=last_start,
        vocab_size=vocab_size,
    )
    reference_start = field_slices["price_ref"].start
    injected_reference = None
    rng, _unused_candidate_key = jax.random.split(rng)

    for token_position in range(message_length):
        if (
            message_factorization == REFERENCE_FIRST
            and token_position == reference_start
        ):
            event_slice = field_slices["event_type"]
            direction_slice = field_slices["direction"]
            event_type = int(
                encoding.decode(
                    working_context[last_start + event_slice.start],
                    *encoder["event_type"],
                )
            )
            if event_type == 1:
                injected_reference = resolve_add_reference_fields()
                working_context = _inject_reference_tokens(
                    working_context,
                    last_start=last_start,
                    reference=injected_reference,
                    encoder=encoder,
                    message_factorization=message_factorization,
                )

        if (
            injected_reference is not None
            and field_slices["price_ref"].start
            <= token_position
            < field_slices["time_ns_ref"].stop
        ):
            continue

        if token_position == absolute_time_start:
            delta_t_s_tokens = working_context[
                last_start + delta_t_s_slice.start : last_start + delta_t_s_slice.stop
            ]
            delta_t_ns_tokens = working_context[
                last_start + delta_t_ns_slice.start : last_start + delta_t_ns_slice.stop
            ]
            time_tokens = absolute_time_tokens(
                delta_t_s_tokens,
                delta_t_ns_tokens,
                previous_time_s,
                previous_time_ns,
                encoder,
            )
            working_context = working_context.at[
                last_start + absolute_time_start : last_start + absolute_time_stop
            ].set(time_tokens)

        if absolute_time_start <= token_position < absolute_time_stop:
            continue

        working_context, _ = mask_last_message_token(working_context, token_position)
        logits = reader.log_probs(working_context, last_start + token_position)
        logits = filter_valid_logits(logits, valid_masks[token_position])
        rng, sample_key = jax.random.split(rng)
        working_context = fill_masked_tokens(
            working_context,
            logits,
            sample_top_n,
            jnp.array([sample_key]),
        )

    return SamplingResult(
        encoded_message=jnp.asarray(
            to_external_order(
                working_context[-message_length:],
                message_factorization,
            )
        ),
        next_rng=rng,
    )
