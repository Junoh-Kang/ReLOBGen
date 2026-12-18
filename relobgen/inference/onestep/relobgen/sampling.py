"""ReLOBGen candidate sampling with live-order reference injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

import relobgen.tokenization.encoding as encoding
from relobgen.configs.token import TokenConfig
from relobgen.inference.onestep.add_fields import resolve_add_reference_fields
from relobgen.reference_selection.selectors import ReferenceSelector
from relobgen.inference.onestep.token_sampling import (
    add_times,
    append_hidden_message,
    fill_masked_tokens,
    filter_valid_logits,
    mask_last_message_token,
    next_token_reader,
)
from relobgen.inference.types import RolloutStepState
from relobgen.reference_selection.eligibility import (
    ReferenceFields,
    SelectedReference,
)
from relobgen.tokenization.constraints import (
    field_syntax_valid_masks,
    rollout_semantic_valid_mask_at,
)
from relobgen.tokenization.encoding import Message_Tokenizer
from relobgen.tokenization.message_factorization import (
    REFERENCE_FIRST,
    REFERENCE_LAST,
    external_positions_in_model_order,
    model_field_slices,
    to_external_order,
)
from relobgen.tokenization.message_schema import RAW_MESSAGE_INDEX


@dataclass(frozen=True)
class SamplingResult:
    encoded_message: jax.Array
    next_rng: jax.Array
    selected_reference: SelectedReference | None
    rejection_reason: str | None


def _inject_model_fields(
    working_context: jax.Array,
    *,
    last_start: int,
    fields: Mapping[str, int],
    encoder: Mapping[str, Any],
) -> jax.Array:
    raw = jnp.full((len(RAW_MESSAGE_INDEX),), encoding.NA_VAL, dtype=jnp.int32)
    for field, value in fields.items():
        raw = raw.at[RAW_MESSAGE_INDEX[field]].set(value)
    external_tokens = encoding.encode_msg(raw, encoder)
    model_tokens = jnp.take(
        external_tokens,
        jnp.asarray(external_positions_in_model_order(REFERENCE_FIRST)),
    )
    for field in fields:
        token_slice = model_field_slices(REFERENCE_FIRST)[field]
        working_context = working_context.at[
            last_start + token_slice.start : last_start + token_slice.stop
        ].set(model_tokens[token_slice])
    return working_context


def _direction_mask(
    encoder: Mapping[str, Any],
    *,
    allow_ask: bool,
    allow_bid: bool,
    vocab_size: int,
) -> jax.Array:
    values, token_ids = encoder["direction"]
    values = np.asarray(values)
    token_ids = np.asarray(token_ids)
    allowed = np.logical_or(
        np.logical_and(values == 0, allow_ask),
        np.logical_and(values == 1, allow_bid),
    )
    return jnp.zeros((vocab_size,), dtype=bool).at[
        jnp.asarray(token_ids[allowed])
    ].set(True)


def _event_mask(
    encoder: Mapping[str, Any],
    *,
    available_events: tuple[bool, bool, bool, bool],
    vocab_size: int,
) -> jax.Array:
    values, token_ids = encoder["event_type"]
    values = np.asarray(values)
    token_ids = np.asarray(token_ids)
    allowed = np.zeros_like(values, dtype=bool)
    for event_type, available in enumerate(available_events, start=1):
        if available:
            allowed |= values == event_type
    return jnp.zeros((vocab_size,), dtype=bool).at[
        jnp.asarray(token_ids[allowed])
    ].set(True)


def sample_candidate(
    message_context: jax.Array,
    book_context: jax.Array,
    train_state: Any,
    model: Any,
    batchnorm: bool,
    encoder: Mapping[str, Any],
    rng: jax.Array,
    *,
    reference_selector: ReferenceSelector,
    field_masking: bool,
    sample_top_n: int = -1,
    token_config: TokenConfig,
    reference_state: RolloutStepState,
) -> SamplingResult:
    """Sample one reference-injected candidate without mutating simulator state."""
    if token_config.factorization != REFERENCE_FIRST:
        raise ValueError("reference injection requires message_factorization='reference_first'")
    if message_context.ndim != 1 or message_context.shape[0] < Message_Tokenizer.MSG_LEN:
        raise ValueError("message_context must be a flat sequence containing one message")

    message_length = Message_Tokenizer.MSG_LEN
    last_start = message_context.shape[0] - message_length
    field_slices = model_field_slices(REFERENCE_FIRST)
    time_s_slice = field_slices["time_s"]
    time_ns_slice = field_slices["time_ns"]
    delta_t_s_slice = field_slices["delta_t_s"]
    delta_t_ns_slice = field_slices["delta_t_ns"]
    absolute_time_start = time_s_slice.start
    absolute_time_stop = time_ns_slice.stop
    previous_external = jnp.asarray(
        to_external_order(message_context[-message_length:], REFERENCE_FIRST)
    )
    previous_time_s, previous_time_ns = encoding.decode_time(
        previous_external[
            model_field_slices(REFERENCE_LAST)["time_s"].start :
            model_field_slices(REFERENCE_LAST)["time_ns"].stop
        ],
        encoder,
    )
    working_context = append_hidden_message(message_context.copy())
    valid_masks = jnp.take(
        field_syntax_valid_masks(),
        jnp.asarray(external_positions_in_model_order(REFERENCE_FIRST)),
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
    event_slice = field_slices["event_type"]
    direction_slice = field_slices["direction"]
    reference_start = field_slices["price_ref"].start
    price_slice = field_slices["price"]
    size_slice = field_slices["size"]
    semantic_positions = {
        field_slices["price"].start,
        field_slices["price"].start + 1,
        field_slices["size"].start,
    }
    selected_reference: SelectedReference | None = None
    injected_reference: ReferenceFields | None = None
    event_type: int | None = None
    rng, _unused_candidate_key = jax.random.split(rng)

    for token_position in range(message_length):
        if token_position == reference_start:
            event_type = int(
                encoding.decode(
                    working_context[last_start + event_slice.start],
                    *encoder["event_type"],
                )
            )
            direction = int(
                encoding.decode(
                    working_context[last_start + direction_slice.start],
                    *encoder["direction"],
                )
            )
            if event_type == 1:
                injected_reference = resolve_add_reference_fields()
            elif event_type in (2, 3):
                selection = reference_selector.select(
                    event_type=event_type,
                    direction=direction,
                    state=reference_state,
                    rng=rng,
                    hidden_state=lambda: reader.hidden(
                        working_context, last_start + reference_start
                    ),
                )
                selected_reference = selection.selected_reference
                rng = selection.next_rng
                injected_reference = selected_reference.fields
            elif event_type == 4:
                selected_reference = reference_selector.passive_best_reference(
                    direction=direction,
                    state=reference_state,
                )
                injected_reference = selected_reference.fields
            else:
                raise ValueError(f"unsupported event type: {event_type}")
            if injected_reference is not None:
                working_context = _inject_model_fields(
                    working_context,
                    last_start=last_start,
                    fields=injected_reference.as_updates(),
                    encoder=encoder,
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
            time_tokens = jnp.hstack(
                [
                    encoding.encode(
                        encoding.split_field(time_s, 2, 3), *encoder["time"]
                    ),
                    encoding.encode(
                        encoding.split_field(time_ns, 3, 3), *encoder["time"]
                    ),
                ]
            )
            working_context = working_context.at[
                last_start + absolute_time_start : last_start + absolute_time_stop
            ].set(time_tokens)

        if absolute_time_start <= token_position < absolute_time_stop:
            continue

        if field_masking and selected_reference is not None:
            if token_position == price_slice.start:
                forced_fields = {"price": selected_reference.fields.price_ref}
                if event_type == 3:
                    forced_fields["size"] = selected_reference.fields.size_ref
                working_context = _inject_model_fields(
                    working_context,
                    last_start=last_start,
                    fields=forced_fields,
                    encoder=encoder,
                )
            if price_slice.start <= token_position < price_slice.stop:
                continue
            if event_type == 3 and token_position == size_slice.start:
                continue

        working_context, _ = mask_last_message_token(working_context, token_position)
        logits = reader.log_probs(working_context, last_start + token_position)
        valid_mask = valid_masks[token_position]
        if token_position == event_slice.start:
            available_events = reference_selector.eligible_events(reference_state)
            if not all(available_events):
                valid_mask = jnp.logical_and(
                    valid_mask,
                    _event_mask(
                        encoder,
                        available_events=available_events,
                        vocab_size=vocab_size,
                    ),
                )
        if token_position == direction_slice.start:
            event_type = int(
                encoding.decode(
                    working_context[last_start + event_slice.start],
                    *encoder["event_type"],
                )
            )
            if event_type != 1:
                allow_ask, allow_bid = reference_selector.eligible_directions(
                    reference_state,
                    event_type=event_type,
                )
                if not (allow_ask or allow_bid):
                    raise ValueError(
                        "event eligibility invariant failed: selected event has "
                        "no eligible direction"
                    )
                if not (allow_ask and allow_bid):
                    valid_mask = jnp.logical_and(
                        valid_mask,
                        _direction_mask(
                            encoder,
                            allow_ask=allow_ask,
                            allow_bid=allow_bid,
                            vocab_size=vocab_size,
                        ),
                    )
        if field_masking and token_position in semantic_positions:
            valid_mask = jnp.logical_and(
                valid_mask,
                rollout_semantic_valid_mask_at(
                    working_context,
                    token_position=token_position,
                    encoder=encoder,
                    mid_price=jnp.asarray(reference_state.mid_price),
                    tick_size=jnp.asarray(reference_state.tick_size),
                    best_bid=jnp.asarray(reference_state.best_bid),
                    best_ask=jnp.asarray(reference_state.best_ask),
                ),
            )
        valid_logits = jnp.where(valid_mask, logits, -jnp.inf)
        logits = filter_valid_logits(
            valid_logits
            - jnp.max(valid_logits, axis=-1, keepdims=True),
            valid_mask,
        )
        rng, sample_key = jax.random.split(rng)
        working_context = fill_masked_tokens(
            working_context,
            logits,
            sample_top_n,
            jnp.array([sample_key]),
        )

    return SamplingResult(
        encoded_message=jnp.asarray(
            to_external_order(working_context[-message_length:], REFERENCE_FIRST)
        ),
        next_rng=rng,
        selected_reference=selected_reference,
        rejection_reason=None,
    )

