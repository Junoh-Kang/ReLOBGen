"""Exact realization for ReLOBGen candidates with an injected live reference."""

from __future__ import annotations

import numpy as np

import relobgen.tokenization.encoding as encoding
from relobgen.configs.token import TokenConfig
from relobgen.inference.onestep.add_fields import resolve_add_reference_fields
from relobgen.inference.types import Accepted, Rejected, RolloutStepState
from relobgen.reference_selection.eligibility import ReferenceFields, SelectedReference
from relobgen.replayability.validity import (
    is_non_marketable_add_price,
    valid_modify_fields,
)
from relobgen.tokenization.decoding import SemanticMessage


class ReferenceInjectionInvariantError(ValueError):
    """A selected live order contradicted the same-step simulator snapshot."""


def _is_special(value: int) -> bool:
    return value in (encoding.NA_VAL, encoding.HIDDEN_VAL, encoding.MASK_VAL)


def _reference_fields(message: SemanticMessage) -> ReferenceFields:
    return ReferenceFields(
        price_ref=message.price_ref,
        size_ref=message.size_ref,
        time_s_ref=message.time_s_ref,
        time_ns_ref=message.time_ns_ref,
    )


def _selected_remaining(
    selected: SelectedReference,
    *,
    direction: int,
    state: RolloutStepState,
) -> tuple[int, int]:
    if state.live_orders is None:
        raise ReferenceInjectionInvariantError("reference injection requires live orders")
    absolute_price = state.mid_price + selected.fields.price_ref * state.tick_size
    remaining = state.live_orders.remaining_quantity(
        direction,
        selected.live_order_id,
        absolute_price,
    )
    if remaining <= 0:
        raise ReferenceInjectionInvariantError(
            "selected live order disappeared before replay"
        )
    return absolute_price, remaining


def _realize_add(
    message: SemanticMessage,
    state: RolloutStepState,
    *,
    token_config: TokenConfig,
) -> Accepted | Rejected:
    if _is_special(message.price) or not bool(
        np.asarray(
            is_non_marketable_add_price(
                np.asarray(message.price),
                direction=np.asarray(message.direction),
                mid_price=np.asarray(state.mid_price),
                tick_size=np.asarray(state.tick_size),
                best_bid=np.asarray(state.best_bid),
                best_ask=np.asarray(state.best_ask),
            )
        )
    ):
        return Rejected("invalid_add_field")
    references = resolve_add_reference_fields()
    if _reference_fields(message) != references:
        raise ReferenceInjectionInvariantError("injected add reference mismatch")
    return Accepted(
        message.with_updates(
            order_id=state.new_order_id,
            absolute_price=state.mid_price + message.price * state.tick_size,
            **references.as_updates(),
        ),
        replay_order_id=state.new_order_id,
    )


def _realize_modify(
    message: SemanticMessage,
    state: RolloutStepState,
    *,
    selected: SelectedReference,
) -> Accepted | Rejected:
    if _reference_fields(message) != selected.fields:
        raise ReferenceInjectionInvariantError("injected resting-order reference mismatch")
    if any(_is_special(value) for value in (message.price, message.size)) or not bool(
        np.asarray(
            valid_modify_fields(
                np.asarray(message.price),
                np.asarray(message.size),
                event_type=np.asarray(message.event_type),
                price_ref=np.asarray(selected.fields.price_ref),
                size_ref=np.asarray(selected.fields.size_ref),
            )
        )
    ):
        return Rejected("invalid_modify_field")
    absolute_price, exact_remaining = _selected_remaining(
        selected,
        direction=message.direction,
        state=state,
    )
    if message.event_type == 2:
        quantity = message.size
        replay_order_id = selected.live_order_id
    elif message.event_type == 3:
        quantity = exact_remaining
        replay_order_id = selected.live_order_id
    else:
        quantity = message.size
        replay_order_id = state.new_order_id
    return Accepted(
        message.with_updates(
            order_id=selected.live_order_id,
            absolute_price=absolute_price,
            size=quantity,
            **selected.fields.as_updates(),
        ),
        replay_order_id=replay_order_id,
    )


def realize_candidate(
    message: SemanticMessage,
    state: RolloutStepState,
    *,
    token_config: TokenConfig,
    selected_reference: SelectedReference | None,
) -> Accepted | Rejected:
    """Realize without reference rerouting or field correction."""
    if message.event_type not in (1, 2, 3, 4) or message.direction not in (0, 1):
        return Rejected("nan_or_invalid_type")
    if message.event_type == 1:
        if selected_reference is not None:
            raise ReferenceInjectionInvariantError("add must not select a resting order")
        outcome = _realize_add(message, state, token_config=token_config)
    elif selected_reference is None:
        raise ReferenceInjectionInvariantError(
            "modify event is missing selected resting order"
        )
    else:
        outcome = _realize_modify(message, state, selected=selected_reference)
    if isinstance(outcome, Rejected):
        return outcome
    return Accepted(
        message=outcome.message,
        replay_order_id=outcome.replay_order_id,
        corrected=False,
    )
