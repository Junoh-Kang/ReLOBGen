"""Shared field-validity predicates and token-mask primitives."""

from __future__ import annotations

import jax.numpy as jnp


SIZE_REFERENCE_CAP = 9_999


def is_non_marketable_add_price(
    price: jnp.ndarray,
    *,
    direction: jnp.ndarray,
    mid_price: jnp.ndarray,
    tick_size: jnp.ndarray,
    best_bid: jnp.ndarray,
    best_ask: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether each relative price is valid for an add."""
    absolute_prices = mid_price + price * tick_size
    return jnp.where(
        direction == 0,
        jnp.logical_or(best_bid <= 0, absolute_prices > best_bid),
        jnp.logical_or(best_ask <= 0, absolute_prices < best_ask),
    )


def valid_modify_size(
    size: jnp.ndarray,
    *,
    event_type: jnp.ndarray,
    size_ref: jnp.ndarray,
) -> jnp.ndarray:
    """Return the cancel/delete/execute size rule for model-facing fields."""
    return jnp.where(
        event_type == 2,
        jnp.logical_and(size >= 1, size < size_ref),
        jnp.where(
            event_type == 3,
            size == size_ref,
            jnp.where(
                event_type == 4,
                jnp.logical_and(size >= 1, size <= size_ref),
                False,
            ),
        ),
    )


def valid_modify_fields(
    price: jnp.ndarray,
    size: jnp.ndarray,
    *,
    event_type: jnp.ndarray,
    price_ref: jnp.ndarray,
    size_ref: jnp.ndarray,
) -> jnp.ndarray:
    """Return equality of price/reference plus the event-specific size rule."""
    return jnp.logical_and(
        price == price_ref,
        valid_modify_size(size, event_type=event_type, size_ref=size_ref),
    )
