"""Baseline correction or rejection of decoded candidates."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

import relobgen.tokenization.encoding as encoding
from relobgen.configs.token import TokenConfig
from relobgen.inference.alphatrade.messages import ALPHATRADE_INIT_ID
from relobgen.inference.onestep.add_fields import validate_injected_add_reference
from relobgen.inference.types import Accepted, Rejected, RolloutStepState
from relobgen.reference_selection.eligibility import (
    ReferenceFields,
    find_matching_eligible_reference,
    selected_live_reference,
)
from relobgen.replayability.validity import (
    SIZE_REFERENCE_CAP,
    is_non_marketable_add_price,
)
from relobgen.tokenization.decoding import SemanticMessage


def classify_order_type(event_type: Any) -> str:
    """Classify a semantic event type into rollout diagnostic buckets."""
    try:
        value = int(np.asarray(event_type).item())
    except (TypeError, ValueError):
        return "unknown"
    if value == 1:
        return "new_limit"
    if value in (2, 3):
        return "cancel_delete"
    if value == 4:
        return "execution"
    return "unknown"


def _is_special(value: int) -> bool:
    return value in (encoding.NA_VAL, encoding.HIDDEN_VAL, encoding.MASK_VAL)


def _inherited_reference_fields(message: SemanticMessage) -> dict[str, int]:
    return {
        "price_ref": message.price_ref,
        "size_ref": message.size_ref,
        "time_s_ref": message.time_s_ref,
        "time_ns_ref": message.time_ns_ref,
    }


def _reference_fields(message: SemanticMessage) -> dict[str, int]:
    return {
        "price_ref": message.price,
        "size_ref": message.size,
        "time_s_ref": message.time_s,
        "time_ns_ref": message.time_ns,
    }


def _na_reference_fields() -> dict[str, int]:
    return {
        "price_ref": encoding.NA_VAL,
        "size_ref": encoding.NA_VAL,
        "time_s_ref": encoding.NA_VAL,
        "time_ns_ref": encoding.NA_VAL,
    }


def _validate_injected_add_reference(
    message: SemanticMessage,
    token_config: TokenConfig,
) -> dict[str, int] | None:
    selected = validate_injected_add_reference(
        token_config.factorization,
        actual=ReferenceFields(**_inherited_reference_fields(message)),
    )
    return None if selected is None else selected.as_updates()


class _ResolvedReference(NamedTuple):
    order_id: int
    absolute_price: int
    fields: dict[str, int]


def _find_reference_message(
    generated: SemanticMessage,
    state: RolloutStepState,
    absolute_price: int,
) -> _ResolvedReference | None:
    if state.live_orders is None:
        return None
    exact = find_matching_eligible_reference(
        state.live_orders.resting_orders(generated.direction),
        event_type=generated.event_type,
        direction=generated.direction,
        fields=ReferenceFields(**_inherited_reference_fields(generated)),
        mid_price=state.mid_price,
        tick_size=state.tick_size,
    )
    if exact is not None:
        return _ResolvedReference(
            order_id=exact.live_order_id,
            absolute_price=state.mid_price + exact.fields.price_ref * state.tick_size,
            fields=exact.fields.as_updates(),
        )
    live_ids = set(state.live_orders.order_ids(generated.direction))
    eligible = [
        message
        for message in state.history
        if message.absolute_price == absolute_price and message.order_id in live_ids
    ]

    def direct_full(message: SemanticMessage) -> bool:
        return (
            message.event_type == 1
            and message.direction == generated.direction
            and message.price == generated.price_ref
            and message.time_s == generated.time_s_ref
            and message.time_ns == generated.time_ns_ref
        )

    def referenced_full(message: SemanticMessage) -> bool:
        return (
            message.direction == generated.direction
            and message.price_ref == generated.price_ref
            and message.time_s_ref == generated.time_s_ref
            and message.time_ns_ref == generated.time_ns_ref
        )

    def direct_reduced(message: SemanticMessage) -> bool:
        return (
            message.event_type == 1
            and message.direction == generated.direction
            and message.price == generated.price_ref
        )

    def referenced_reduced(message: SemanticMessage) -> bool:
        return (
            message.direction == generated.direction
            and message.price_ref == generated.price_ref
        )

    for matcher in (direct_full, referenced_full, direct_reduced, referenced_reduced):
        for message in eligible:
            current = selected_live_reference(
                state.live_orders.resting_orders(generated.direction),
                live_order_id=message.order_id,
                mid_price=state.mid_price,
                tick_size=state.tick_size,
            )
            if (
                current is not None
                and current.fields.size_ref == generated.size_ref
                and matcher(message)
            ):
                return _ResolvedReference(
                    order_id=current.live_order_id,
                    absolute_price=(
                        state.mid_price + current.fields.price_ref * state.tick_size
                    ),
                    fields=current.fields.as_updates(),
                )
    return None


def _realize_new_limit(
    message: SemanticMessage,
    state: RolloutStepState,
    *,
    token_config: TokenConfig,
) -> Accepted | Rejected:
    references = _validate_injected_add_reference(message, token_config)
    if references is None:
        references = _na_reference_fields()
    absolute_price = state.mid_price + message.price * state.tick_size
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
        return Rejected("marketable_new_limit")
    return Accepted(
        message.with_updates(
            order_id=state.new_order_id,
            absolute_price=absolute_price,
            **references,
        ),
        replay_order_id=state.new_order_id,
    )


def _realize_cancel_delete(
    message: SemanticMessage,
    state: RolloutStepState,
    *,
    baseline_init: bool,
) -> Accepted | Rejected:
    if state.live_orders is None:
        return Rejected("missing_reference_or_no_volume")
    absolute_price = state.mid_price + message.price * state.tick_size
    missing_reference = any(
        _is_special(value)
        for value in (
            message.price_ref,
            message.size_ref,
            message.time_s_ref,
            message.time_ns_ref,
        )
    )
    referenced = None
    if not missing_reference:
        referenced = _find_reference_message(message, state, absolute_price)
    if referenced is None and not baseline_init:
        return Rejected("missing_reference_or_no_volume")
    if referenced is None:
        remaining = _remaining_init_volume(
            state,
            direction=message.direction,
            absolute_price=absolute_price,
        )
        if remaining <= 0:
            return Rejected("missing_reference_or_no_volume")
        order_id = ALPHATRADE_INIT_ID
        reference_fields = (
            _na_reference_fields()
            if missing_reference
            else _inherited_reference_fields(message)
        )
        reference_price = message.price
    else:
        remaining = state.live_orders.remaining_quantity(
            message.direction,
            referenced.order_id,
            referenced.absolute_price,
        )
        order_id = referenced.order_id
        reference_fields = referenced.fields
        reference_price = referenced.fields["price_ref"]
    if remaining <= 0:
        return Rejected("missing_reference_or_no_volume")
    saturated_delete = referenced is not None and (
        message.event_type == 3
        and message.price == message.price_ref
        and message.size == message.size_ref == SIZE_REFERENCE_CAP
        and remaining > SIZE_REFERENCE_CAP
    )
    if saturated_delete:
        event_type = 3
        quantity = remaining
    else:
        event_type = message.event_type
        quantity = message.size
        if quantity >= remaining:
            quantity = remaining
            if event_type == 2:
                event_type = 3
        elif event_type == 3:
            event_type = 2
    return Accepted(
        message.with_updates(
            order_id=order_id,
            event_type=event_type,
            absolute_price=absolute_price,
            price=reference_price,
            size=quantity,
            **reference_fields,
        ),
        replay_order_id=order_id,
    )


def _remaining_init_volume(
    state: RolloutStepState,
    *,
    direction: int,
    absolute_price: int,
) -> int:
    if state.live_orders is None:
        return 0
    orders = state.live_orders.resting_orders(direction)
    init_rows = np.logical_and(
        np.asarray(orders.live_order_id) <= ALPHATRADE_INIT_ID,
        np.asarray(orders.absolute_price) == absolute_price,
    )
    return int(np.asarray(orders.remaining_size)[init_rows].sum())


def _realize_execution(
    message: SemanticMessage,
    state: RolloutStepState,
) -> Accepted | Rejected:
    if state.live_orders is None:
        return Rejected("empty_book_execution")
    passive_order = state.live_orders.next_executable_order(message.direction)
    if passive_order is None:
        return Rejected("empty_book_execution")
    referenced = next(
        (
            historical
            for historical in state.history
            if historical.order_id == passive_order.order_id
        ),
        None,
    )
    if referenced is None:
        references = _na_reference_fields()
    elif referenced.event_type == 1:
        references = _reference_fields(referenced)
    else:
        references = _inherited_reference_fields(referenced)
    return Accepted(
        message.with_updates(
            order_id=passive_order.order_id,
            absolute_price=passive_order.price,
            size=min(message.size, passive_order.quantity),
            **references,
        ),
        replay_order_id=state.new_order_id,
    )


def realize_candidate(
    message: SemanticMessage,
    state: RolloutStepState,
    *,
    token_config: TokenConfig,
    baseline_init: bool = False,
) -> Accepted | Rejected:
    """Correct a baseline candidate against read-only state, or reject it."""
    if message.event_type not in (1, 2, 3, 4) or message.direction not in (0, 1):
        return Rejected("nan_or_invalid_type")
    if message.event_type == 1:
        outcome = _realize_new_limit(message, state, token_config=token_config)
    elif message.event_type in (2, 3):
        outcome = _realize_cancel_delete(
            message,
            state,
            baseline_init=baseline_init,
        )
    else:
        outcome = _realize_execution(message, state)
    if isinstance(outcome, Rejected):
        return outcome
    return Accepted(
        message=outcome.message,
        replay_order_id=outcome.replay_order_id,
        corrected=_was_corrected(message, outcome.message),
    )


def _was_corrected(
    generated: SemanticMessage,
    realized: SemanticMessage,
) -> bool:
    """Classify correction once from model-facing semantic fields."""
    fields = (
        "event_type",
        "direction",
        "price",
        "size",
        "price_ref",
        "size_ref",
        "time_s_ref",
        "time_ns_ref",
    )
    for field in fields:
        if field == "size" and _is_large_delete_derivation(generated, realized):
            continue
        if getattr(generated, field) != getattr(realized, field):
            return True
    return False


def _is_large_delete_derivation(
    generated: SemanticMessage,
    realized: SemanticMessage,
) -> bool:
    return (
        generated.event_type == 3
        and realized.event_type == 3
        and generated.price == generated.price_ref
        and generated.size == generated.size_ref == SIZE_REFERENCE_CAP
        and realized.size >= SIZE_REFERENCE_CAP
    )
