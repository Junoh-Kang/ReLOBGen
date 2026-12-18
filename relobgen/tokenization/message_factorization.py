"""Shape-preserving message layouts used at the model input boundary."""

from __future__ import annotations

import numpy as np

from relobgen.tokenization.message_schema import (
    EXTERNAL_MESSAGE_LENGTH,
    FIELD_NAMES,
    external_field_slice,
)


REFERENCE_LAST = "reference_last"
REFERENCE_FIRST = "reference_first"
MESSAGE_FACTORIZATIONS = (REFERENCE_LAST, REFERENCE_FIRST)

_FIELD_ORDERS = {
    REFERENCE_LAST: FIELD_NAMES,
    REFERENCE_FIRST: (
        "event_type",
        "direction",
        "price_ref",
        "size_ref",
        "time_s_ref",
        "time_ns_ref",
        "price",
        "size",
        "delta_t_s",
        "delta_t_ns",
        "time_s",
        "time_ns",
    ),
}

def field_order(message_factorization: str) -> tuple[str, ...]:
    """Return semantic fields in the selected model-native order."""
    try:
        return _FIELD_ORDERS[message_factorization]
    except KeyError as exc:
        choices = ", ".join(MESSAGE_FACTORIZATIONS)
        raise ValueError(
            f"unknown message_factorization={message_factorization!r}; "
            f"expected one of: {choices}"
        ) from exc


def external_positions_in_model_order(message_factorization: str) -> np.ndarray:
    """Return each model-native position's source position in external order."""
    positions = [
        position
        for field in field_order(message_factorization)
        for position in range(
            external_field_slice(field).start,
            external_field_slice(field).stop,
        )
    ]
    return np.asarray(positions, dtype=np.int64)


def model_field_slices(message_factorization: str) -> dict[str, slice]:
    """Return model-native token slices keyed by semantic field name."""
    slices = {}
    start = 0
    for field in field_order(message_factorization):
        external_slice = external_field_slice(field)
        stop = start + external_slice.stop - external_slice.start
        slices[field] = slice(start, stop)
        start = stop
    return slices


def _validate_messages(messages: np.ndarray) -> np.ndarray:
    values = np.asarray(messages)
    if values.ndim == 0 or values.shape[-1] != EXTERNAL_MESSAGE_LENGTH:
        raise ValueError(
            "encoded messages must have a final dimension of "
            f"{EXTERNAL_MESSAGE_LENGTH} tokens"
        )
    return values


def to_model_order(messages, message_factorization: str):
    """Reorder external encoded messages into the selected model layout."""
    values = _validate_messages(messages)
    positions = external_positions_in_model_order(message_factorization)
    return np.take(values, positions, axis=-1)


def to_external_order(messages, message_factorization: str):
    """Restore model-native encoded messages to the external LOBS5 layout."""
    values = _validate_messages(messages)
    inverse = np.argsort(external_positions_in_model_order(message_factorization))
    return np.take(values, inverse, axis=-1)
