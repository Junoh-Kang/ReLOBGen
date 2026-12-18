"""AlphaTrade orderbook helpers adapted from upstream LOBS5 inference."""

from __future__ import annotations

from typing import NamedTuple, Optional, Union

import jax
import numpy as onp
import pandas as pd

from relobgen.data.book_representation import AbsoluteBook
from relobgen.inference.alphatrade.messages import (
    init_msgs_from_absolute_book,
    init_msgs_from_l2,
    init_msgs_from_resting_orders,
    msgs_to_jnp,
    raw_msgs_to_alphatrade,
)
from relobgen.inference.alphatrade.path import import_alphatrade_module


RESTING_ORDER_HEADROOM = 500


class ReplayResult(NamedTuple):
    simulator_messages: jax.Array
    l2_before: jax.Array
    l2_after: jax.Array
    trades: jax.Array
    best_bid: int
    best_ask: int


def _orderbook_cls():
    return import_alphatrade_module("gymnax_exchange.jaxob.jorderbook").OrderBook


def reset_orderbook(
        b,
        l2_book: Optional[Union[pd.Series, onp.ndarray]] = None,
    ) -> None:
    """Reset AlphaTrade orderbook arrays and optionally seed from L2 state."""
    b.bids = b.bids.at[:].set(-1)
    b.asks = b.asks.at[:].set(-1)
    b.trades = b.trades.at[:].set(-1)
    if l2_book is not None:
        msgs = init_msgs_from_l2(l2_book)
        b.process_orders_array(msgs)


def initialize_order_book_from_levels(b, levels: AbsoluteBook) -> None:
    """Reset and seed a simulator from restored absolute L10 liquidity."""
    b.bids = b.bids.at[:].set(-1)
    b.asks = b.asks.at[:].set(-1)
    b.trades = b.trades.at[:].set(-1)
    msgs = init_msgs_from_absolute_book(levels)
    if len(msgs):
        b.process_orders_array(msgs)


def copy_orderbook(b):
    OrderBook = _orderbook_cls()
    b_copy = OrderBook(nOrders=b.nOrders, nTrades=b.nTrades)
    b_copy.bids = b.bids.copy()
    b_copy.asks = b.asks.copy()
    b_copy.trades = b.trades.copy()
    return b_copy


def get_sim(
        init_l2_book: jax.Array,
        replay_msgs_raw: jax.Array,
        simulator_capacity: int,
    ) -> object:
    """Initialize AlphaTrade and replay raw messages into the simulator."""
    OrderBook = _orderbook_cls()
    sim = OrderBook(simulator_capacity, 100)
    reset_orderbook(sim, init_l2_book)
    replay = msgs_to_jnp(replay_msgs_raw)
    if replay.size:
        sim.process_orders_array(replay)
    return sim


def get_sim_from_absolute_book(
        initial_book: AbsoluteBook,
        replay_msgs_raw: jax.Array,
        simulator_capacity: int,
    ) -> object:
    """Initialize from restored levels and replay the conditioning messages."""
    OrderBook = _orderbook_cls()
    sim = OrderBook(simulator_capacity, 100)
    initialize_order_book_from_levels(sim, initial_book)
    replay = msgs_to_jnp(replay_msgs_raw)
    if replay.size:
        sim.process_orders_array(replay)
    return sim


def resting_order_capacity(
    resting_orders: onp.ndarray,
    *,
    minimum_capacity: int,
) -> int:
    """Return per-side capacity with fixed generated-order headroom."""
    if minimum_capacity <= 0:
        raise ValueError("minimum_capacity must be positive")
    orders = onp.asarray(resting_orders)
    init_msgs_from_resting_orders(orders)
    max_side_rows = max(
        int(onp.count_nonzero(orders[:, 1] == -1)),
        int(onp.count_nonzero(orders[:, 1] == 1)),
    )
    return max(minimum_capacity, max_side_rows + RESTING_ORDER_HEADROOM)


def aggregate_resting_orders_as_init_levels(
    resting_orders: onp.ndarray,
) -> AbsoluteBook:
    """Collapse one resting-order snapshot to upstream-style INIT price levels."""
    orders = onp.asarray(resting_orders)
    init_msgs_from_resting_orders(orders)
    return AbsoluteBook(
        asks=_aggregate_side_as_init_levels(orders, side=-1),
        bids=_aggregate_side_as_init_levels(orders, side=1),
    )


def _aggregate_side_as_init_levels(orders: onp.ndarray, *, side: int) -> onp.ndarray:
    side_orders = orders[orders[:, 1] == side]
    if not len(side_orders):
        return onp.empty((0, 2), dtype=onp.int32)
    prices, inverse = onp.unique(side_orders[:, 2], return_inverse=True)
    quantities = onp.zeros(len(prices), dtype=onp.int64)
    onp.add.at(quantities, inverse, side_orders[:, 3])
    int32 = onp.iinfo(onp.int32)
    if onp.any(quantities > int32.max):
        raise ValueError("aggregated INIT quantity must fit in int32")
    levels = onp.column_stack((prices, quantities)).astype(onp.int32, copy=False)
    if side == 1:
        levels = levels[::-1]
    return levels


def get_sim_from_resting_orders(
    resting_orders: onp.ndarray,
    *,
    minimum_capacity: int,
    aggregate_as_init: bool = False,
) -> object:
    """Initialize from individual orders or upstream-style aggregate INIT levels."""
    if not isinstance(aggregate_as_init, bool):
        raise ValueError("aggregate_as_init must be boolean")
    if aggregate_as_init:
        init_messages = init_msgs_from_absolute_book(
            aggregate_resting_orders_as_init_levels(resting_orders)
        )
    else:
        init_messages = init_msgs_from_resting_orders(resting_orders)
    capacity = resting_order_capacity(
        resting_orders,
        minimum_capacity=minimum_capacity,
    )
    OrderBook = _orderbook_cls()
    sim = OrderBook(capacity, 100)
    if len(init_messages):
        sim.process_orders_array(init_messages)
    return sim


def replay_raw_messages(
    init_l2_book: onp.ndarray | jax.Array,
    raw_messages: onp.ndarray | jax.Array,
    *,
    sim_book_levels: int = 20,
    sim_queue_len: int = 100,
) -> ReplayResult:
    """Initialize AlphaTrade from L2 state and replay raw messages."""
    if sim_book_levels <= 0:
        raise ValueError(f"sim_book_levels must be positive, got {sim_book_levels}")
    if sim_queue_len <= 0:
        raise ValueError(f"sim_queue_len must be positive, got {sim_queue_len}")

    OrderBook = _orderbook_cls()
    sim = OrderBook(sim_book_levels * sim_queue_len, 100)
    reset_orderbook(sim, init_l2_book)
    l2_before = sim.get_L2_state(sim_book_levels)
    simulator_messages = raw_msgs_to_alphatrade(raw_messages)
    trades = sim.process_orders_array(simulator_messages)
    l2_after = sim.get_L2_state(sim_book_levels)
    return ReplayResult(
        simulator_messages=simulator_messages,
        l2_before=l2_before,
        l2_after=l2_after,
        trades=trades,
        best_bid=int(sim.get_best_bid()),
        best_ask=int(sim.get_best_ask()),
    )
