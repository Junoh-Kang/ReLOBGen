"""Book artifact representation names shared by preprocessing and loading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


RAW_L2 = "raw_l2"

TICK_GRID_LEVELS = 500
RAW_L2_LEVELS = 10
RAW_L2_WIDTH = 1 + 4 * RAW_L2_LEVELS


@dataclass(frozen=True)
class AbsoluteBook:
    """Absolute-price liquidity used to seed the AlphaTrade simulator.

    Both arrays have shape ``(levels, 2)`` with ``[price, positive_quantity]``
    rows.  Asks are sorted by ascending price and bids by descending price.
    """

    asks: np.ndarray
    bids: np.ndarray


def absolute_book_from_raw_l2(stored_book_row: np.ndarray) -> AbsoluteBook:
    """Build the AlphaTrade seed levels from one persisted raw-L2 row."""
    row = np.asarray(stored_book_row)
    if row.ndim != 1 or row.shape[0] != RAW_L2_WIDTH:
        raise ValueError(
            f"raw_l2 source row must have width {RAW_L2_WIDTH}, got {row.shape}"
        )

    levels = row[1:].reshape(RAW_L2_LEVELS, 4).astype(np.int32, copy=False)
    asks = _positive_levels(levels[:, :2], side="ask")
    bids = _positive_levels(levels[:, 2:], side="bid")
    return AbsoluteBook(asks=asks, bids=bids)


def _positive_levels(levels: np.ndarray, *, side: str) -> np.ndarray:
    prices = levels[:, 0]
    quantities = levels[:, 1]
    placeholder = (prices == 0) & (quantities == 0)
    invalid = ~placeholder & ((prices <= 0) | (quantities <= 0))
    if np.any(invalid):
        raise ValueError(
            f"raw_l2 {side} levels must use positive price and quantity or [0, 0]"
        )

    result = levels[~placeholder]
    if side == "ask":
        return result[np.argsort(result[:, 0], kind="stable")]
    return result[np.argsort(-result[:, 0], kind="stable")]


def prepare_model_book(book_data, *, book_grid_levels: int, tick_size: int):
    """Convert persisted raw-L2 rows to the model-facing dense tensor.

    The leading reference-price delta is retained, so the output width is always
    ``book_grid_levels + 1``.
    """
    if book_grid_levels <= 0:
        raise ValueError("book_grid_levels must be positive")
    if book_data.shape[-1] != RAW_L2_WIDTH:
        raise ValueError(
            f"raw_l2 source width must be {RAW_L2_WIDTH}, got {book_data.shape[-1]}"
        )
    return model_book_from_l2(
        book_data,
        book_grid_levels=book_grid_levels,
        tick_size=tick_size,
    )


def reference_price_from_best_quotes(best_ask, best_bid, *, tick_size: int):
    """Return the canonical floor-to-tick book reference price."""
    if tick_size <= 0:
        raise ValueError("tick_size must be positive")
    return ((best_ask + best_bid) // (2 * tick_size)) * tick_size


def model_book_from_l2(book_data, *, book_grid_levels: int, tick_size: int):
    """Project absolute interleaved L2 levels into the canonical model grid."""
    import jax.numpy as jnp

    if tick_size <= 0:
        raise ValueError("tick_size must be positive")
    l2_width = book_data.shape[-1] - 1
    if l2_width <= 0 or l2_width % 4:
        raise ValueError(
            "L2 source width after mid_diff must be a positive multiple of 4, "
            f"got {l2_width}"
        )

    l2_levels = l2_width // 4
    mid_diff = book_data[..., :1]
    l2 = book_data[..., 1:].reshape((*book_data.shape[:-1], 2 * l2_levels, 2))
    prices = l2[..., 0].astype(jnp.int32)
    volumes = l2[..., 1].astype(jnp.int32)
    reference_price = reference_price_from_best_quotes(
        prices[..., 0], prices[..., 1], tick_size=tick_size
    )
    indices = jnp.trunc(
        (prices - reference_price[..., None]) / tick_size
    ).astype(jnp.int32) + book_grid_levels // 2
    ask_slots = (jnp.arange(2 * l2_levels) % 2) == 0
    signed_volumes = jnp.where(ask_slots, -volumes, volumes)

    flat_indices = indices.reshape((-1, 2 * l2_levels))
    flat_volumes = signed_volumes.reshape((-1, 2 * l2_levels))
    valid = (flat_indices >= 0) & (flat_indices < book_grid_levels)
    safe_indices = jnp.where(valid, flat_indices, book_grid_levels)
    safe_volumes = jnp.where(valid, flat_volumes, 0)
    rows = jnp.arange(flat_indices.shape[0])[:, None]
    dense = jnp.zeros(
        (flat_indices.shape[0], book_grid_levels + 1), dtype=jnp.int32
    )
    dense = dense.at[rows, safe_indices].set(safe_volumes)
    tick_grid = dense[:, :book_grid_levels].reshape(
        (*book_data.shape[:-1], book_grid_levels)
    )
    return _model_book_from_tick_grid(mid_diff, tick_grid)


def _model_book_from_tick_grid(mid_diff, tick_grid):
    """Apply the upstream LOBS5 model scale to an already signed tick grid."""
    import jax.numpy as jnp

    return jnp.concatenate(
        (mid_diff.astype(jnp.float32), tick_grid.astype(jnp.float32) / 1000),
        axis=-1,
    )
