"""AlphaTrade observation and one-message replay boundary."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from relobgen.inference.alphatrade.path import orderbook_arrays
from relobgen.inference.alphatrade.messages import ALPHATRADE_INIT_ID
from relobgen.inference.types import (
    Accepted,
    LiveOrder,
    ReplayStepResult,
    RolloutStepState,
)
from relobgen.reference_selection.eligibility import RestingOrderBatch
from relobgen.tokenization.decoding import SemanticMessage


def _as_int(value: Any) -> int:
    return int(np.asarray(value).item())


class AlphaTradeLiveOrderView:
    """Read-only semantic queries over an AlphaTrade order book."""

    def __init__(self, simulator: Any) -> None:
        self.__simulator = simulator

    def _side_array(self, side: int):
        if side == 0:
            return self.__simulator.asks
        if side == 1:
            return self.__simulator.bids
        raise ValueError(f"invalid direction: {side}")

    def volume_at_price(self, side: int, price: int) -> int:
        return _as_int(
            orderbook_arrays.get_volume_at_price(self._side_array(side), price)
        )

    def order_ids(self, side: int) -> tuple[int, ...]:
        values = np.asarray(
            orderbook_arrays.get_order_ids(self._side_array(side))
        ).reshape(-1)
        return tuple(int(value) for value in values)

    def remaining_quantity(self, side: int, order_id: int, price: int) -> int:
        order = orderbook_arrays.get_order_by_id_and_price(
            self._side_array(side),
            order_id,
            price,
        )
        return _as_int(order[1])

    def resting_orders(self, side: int) -> RestingOrderBatch:
        rows = self._side_array(side)
        return RestingOrderBatch(
            absolute_price=rows[:, 0],
            remaining_size=rows[:, 1],
            live_order_id=rows[:, 2],
            time_s=rows[:, 4],
            time_ns=rows[:, 5],
            is_individual=rows[:, 2] > ALPHATRADE_INIT_ID,
        )

    def next_executable_order(self, side: int) -> LiveOrder | None:
        order = orderbook_arrays.get_next_executable_order(
            side,
            self._side_array(side),
        )
        if _as_int(order[1]) == -1:
            return None
        return LiveOrder(
            price=_as_int(order[0]),
            quantity=_as_int(order[1]),
            order_id=_as_int(order[3]),
        )


def observe_step_state(
    simulator: Any,
    *,
    mid_price: int,
    new_order_id: int,
    tick_size: int,
    history: tuple[SemanticMessage, ...],
) -> RolloutStepState:
    """Snapshot the read-only state shared by retries at one message boundary."""
    return RolloutStepState(
        mid_price=_as_int(mid_price),
        new_order_id=int(new_order_id),
        tick_size=int(tick_size),
        best_bid=_as_int(simulator.get_best_bid()),
        best_ask=_as_int(simulator.get_best_ask()),
        history=history,
        live_orders=AlphaTradeLiveOrderView(simulator),
    )


def simulator_message(accepted: Accepted) -> jax.Array:
    """Adapt a realized semantic message to AlphaTrade's eight fields."""
    message = accepted.message
    return jnp.asarray(
        [
            message.event_type,
            (message.direction * 2) - 1,
            message.size,
            message.absolute_price,
            0,
            accepted.replay_order_id,
            message.time_s,
            message.time_ns,
        ],
        dtype=jnp.int32,
    )


def replay_accepted(
    accepted: Accepted,
    simulator: Any,
    *,
    book_levels: int = 20,
) -> ReplayStepResult:
    """Apply one accepted message once and return simulator observations."""
    adapted = simulator_message(accepted)
    changed_slot = simulator.process_order_array_with_slot(adapted)
    return ReplayStepResult(
        simulator_message=adapted,
        l2_book_state=simulator.get_L2_state(book_levels),
        changed_slot=changed_slot,
    )
