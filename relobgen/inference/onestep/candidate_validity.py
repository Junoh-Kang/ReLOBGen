"""Candidate validity over a completed decoded model-facing message."""

from __future__ import annotations

from typing import Literal

import numpy as np

import relobgen.tokenization.encoding as encoding
from relobgen.inference.types import Accepted, CandidateValidity, RolloutStepState
from relobgen.reference_selection.eligibility import (
    ReferenceFields,
    find_matching_eligible_reference,
)
from relobgen.replayability.validity import valid_modify_fields
from relobgen.tokenization.decoding import SemanticMessage


GeneratedEventType = Literal["add", "cancel", "delete", "execute"]


class GeneratedCandidateInvariantError(ValueError):
    """A decoded event type or direction is outside the model contract."""


def assess_candidate(
    message: SemanticMessage,
    state: RolloutStepState,
) -> CandidateValidity:
    """Assess generated fields and reference identity against pre-message state."""
    event_type = _generated_event_type(message)
    if event_type == "add":
        return CandidateValidity(
            event_type="add",
            invalid_field=_invalid_add_field(message, state),
            invalid_reference=None,
        )
    exact_reference = _has_exact_eligible_reference(message, state, event_type)
    return CandidateValidity(
        event_type=event_type,
        invalid_field=_invalid_modify_field(message, event_type),
        invalid_reference=not exact_reference,
    )


def finalize_baseline_validity(
    validity: CandidateValidity,
    generated: SemanticMessage,
    outcome: Accepted,
) -> CandidateValidity:
    """Record baseline execution reference rewrites as invalid references.

    Baseline execution realization may reconstruct the passive order's
    reference fields from history.  A candidate whose pre-message live-order
    tuple matched can therefore still require a model-facing reference rewrite.
    That candidate is not replayable as generated.
    """
    if validity.event_type != "execute":
        return validity
    realized = outcome.message
    if all(
        getattr(generated, field) == getattr(realized, field)
        for field in ("price_ref", "size_ref", "time_s_ref", "time_ns_ref")
    ):
        return validity
    return CandidateValidity(
        event_type=validity.event_type,
        invalid_field=validity.invalid_field,
        invalid_reference=True,
    )


def _generated_event_type(message: SemanticMessage) -> GeneratedEventType:
    """Return the generated event type, rejecting impossible decoded values."""
    event_type = _as_int(message.event_type)
    direction = _as_int(message.direction)
    if event_type not in (1, 2, 3, 4) or direction not in (0, 1):
        raise GeneratedCandidateInvariantError(
            "invalid_generated_event_or_direction: "
            f"event_type={message.event_type!r}, direction={message.direction!r}"
        )
    return {1: "add", 2: "cancel", 3: "delete", 4: "execute"}[event_type]


def _invalid_add_field(message: SemanticMessage, state: RolloutStepState) -> bool:
    if _is_special(message.price):
        return True
    absolute_price = state.mid_price + message.price * state.tick_size
    if message.direction == 0:
        return state.best_bid > 0 and absolute_price <= state.best_bid
    return state.best_ask > 0 and absolute_price >= state.best_ask


def _invalid_modify_field(
    message: SemanticMessage,
    event_type: GeneratedEventType,
) -> bool:
    if any(_is_special(value) for value in (message.price, message.size)):
        return True
    return not bool(
        valid_modify_fields(
            np.asarray(message.price),
            np.asarray(message.size),
            event_type=np.asarray({"cancel": 2, "delete": 3, "execute": 4}[event_type]),
            price_ref=np.asarray(message.price_ref),
            size_ref=np.asarray(message.size_ref),
        )
    )


def _has_exact_eligible_reference(
    message: SemanticMessage,
    state: RolloutStepState,
    event_type: GeneratedEventType,
) -> bool:
    if any(
        _is_special(value)
        for value in (
            message.price_ref,
            message.size_ref,
            message.time_s_ref,
            message.time_ns_ref,
        )
    ):
        return False
    live_orders = state.live_orders
    if live_orders is None:
        return False
    return (
        find_matching_eligible_reference(
            live_orders.resting_orders(message.direction),
            event_type={"cancel": 2, "delete": 3, "execute": 4}[event_type],
            direction=message.direction,
            fields=ReferenceFields(
                price_ref=message.price_ref,
                size_ref=message.size_ref,
                time_s_ref=message.time_s_ref,
                time_ns_ref=message.time_ns_ref,
            ),
            mid_price=state.mid_price,
            tick_size=state.tick_size,
        )
        is not None
    )


def _as_int(value: object) -> int:
    try:
        return int(np.asarray(value).item())
    except (TypeError, ValueError) as exc:
        raise GeneratedCandidateInvariantError(
            f"invalid_generated_event_or_direction: non-scalar value {value!r}"
        ) from exc


def _is_special(value: int) -> bool:
    return value in (encoding.NA_VAL, encoding.HIDDEN_VAL, encoding.MASK_VAL)
