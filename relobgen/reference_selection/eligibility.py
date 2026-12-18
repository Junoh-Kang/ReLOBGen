"""Live-reference eligibility, lookup, and rollout cache ownership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from relobgen.replayability.validity import SIZE_REFERENCE_CAP

if TYPE_CHECKING:
    from relobgen.inference.types import RolloutStepState


@dataclass(frozen=True)
class ReferenceFields:
    """Model-facing representation of one live resting order."""

    price_ref: int
    size_ref: int
    time_s_ref: int
    time_ns_ref: int

    def as_updates(self) -> dict[str, int]:
        return {
            "price_ref": self.price_ref,
            "size_ref": self.size_ref,
            "time_s_ref": self.time_s_ref,
            "time_ns_ref": self.time_ns_ref,
        }


@dataclass(frozen=True)
class RestingOrderBatch:
    """Fixed-capacity live resting orders for one direction.

    Rollout passes JAX arrays and snapshot training passes NumPy arrays.  The
    shared eligibility kernel preserves the input array backend in its mask.
    """

    absolute_price: jax.Array | np.ndarray
    remaining_size: jax.Array | np.ndarray
    live_order_id: jax.Array | np.ndarray
    time_s: jax.Array | np.ndarray
    time_ns: jax.Array | np.ndarray
    is_individual: jax.Array | np.ndarray

    def __post_init__(self) -> None:
        shape = self.absolute_price.shape
        if any(value.shape != shape for value in self._fields()):
            raise ValueError("resting-order batch fields must have one shared shape")

    def _fields(self) -> tuple[jax.Array | np.ndarray, ...]:
        return (
            self.remaining_size,
            self.live_order_id,
            self.time_s,
            self.time_ns,
            self.is_individual,
        )


@dataclass(frozen=True)
class EligibleReferenceSet:
    """One event-specific eligible mask over an already-selected direction."""

    orders: RestingOrderBatch
    mask: jax.Array | np.ndarray
    direction: int
    mid_price: int
    tick_size: int

    @property
    def count(self) -> jax.Array | np.generic:
        return _array_module(self.mask).count_nonzero(self.mask)


@dataclass(frozen=True)
class SelectedReference:
    """Selected simulator identity and the fields injected to the model."""

    live_order_id: int
    fields: ReferenceFields


def eligible_reference_set(
    orders: RestingOrderBatch,
    *,
    event_type: int,
    direction: int,
    mid_price: int,
    tick_size: int,
    eligible_level_limit: int | None = None,
) -> EligibleReferenceSet:
    """Return one event-specific eligible mask from the shared order rule."""
    array_module = _array_module(orders.absolute_price)
    return EligibleReferenceSet(
        orders=orders,
        mask=_eligible_reference_mask(
            orders,
            event_type=event_type,
            direction=direction,
            eligible_level_limit=eligible_level_limit,
            array_module=array_module,
        ),
        direction=int(direction),
        mid_price=int(mid_price),
        tick_size=int(tick_size),
    )


def find_matching_eligible_reference(
    orders: RestingOrderBatch,
    *,
    event_type: int,
    direction: int,
    fields: ReferenceFields,
    mid_price: int,
    tick_size: int,
) -> SelectedReference | None:
    """Return the eligible live order whose model-facing tuple exactly matches."""
    eligible = eligible_reference_set(
        orders,
        event_type=event_type,
        direction=direction,
        mid_price=mid_price,
        tick_size=tick_size,
    )
    for index in np.flatnonzero(np.asarray(eligible.mask)):
        selected = _materialize_reference(
            orders,
            index=int(index),
            mid_price=mid_price,
            tick_size=tick_size,
        )
        if selected is not None and selected.fields == fields:
            return selected
    return None


def selected_live_reference(
    orders: RestingOrderBatch,
    *,
    live_order_id: int,
    mid_price: int,
    tick_size: int,
) -> SelectedReference | None:
    """Return one current individual live order by its simulator identity."""
    for index in np.flatnonzero(
        np.logical_and(
            np.asarray(orders.is_individual),
            np.asarray(orders.live_order_id) == live_order_id,
        )
    ):
        remaining = int(np.asarray(orders.remaining_size[index]))
        if remaining <= 0:
            continue
        return _materialize_reference(
            orders,
            index=int(index),
            mid_price=mid_price,
            tick_size=tick_size,
        )
    return None


def _array_module(value: jax.Array | np.ndarray):
    return np if isinstance(value, np.ndarray) else jnp


def _eligible_reference_mask(
    orders: RestingOrderBatch,
    *,
    event_type: int,
    direction: int,
    eligible_level_limit: int | None,
    array_module,
) -> jax.Array | np.ndarray:
    """Apply active -> top-level -> event-specific eligibility once."""
    if direction not in (0, 1):
        raise ValueError(f"invalid direction: {direction}")
    if eligible_level_limit is not None and eligible_level_limit <= 0:
        raise ValueError("eligible_level_limit must be positive")
    active = array_module.logical_and(orders.is_individual, orders.remaining_size > 0)
    if event_type in (2, 3):
        if eligible_level_limit is not None:
            active = array_module.logical_and(
                active,
                _top_price_level_mask(
                    orders,
                    active,
                    direction=direction,
                    level_limit=eligible_level_limit,
                    array_module=array_module,
                ),
            )
        if event_type == 2:
            return array_module.logical_and(active, orders.remaining_size > 1)
        return active
    if event_type == 4:
        return _passive_fifo_head_mask(
            orders,
            active,
            direction=direction,
            array_module=array_module,
        )
    if event_type == 1:
        return array_module.zeros_like(active, dtype=bool)
    raise ValueError(f"unsupported event_type for eligible references: {event_type}")


def _top_price_level_mask(
    orders: RestingOrderBatch,
    active: jax.Array | np.ndarray,
    *,
    direction: int,
    level_limit: int,
    array_module,
) -> jax.Array | np.ndarray:
    """Keep active orders within the best same-side occupied price levels."""
    prices = orders.absolute_price
    ranked_prices = prices if direction == 0 else -prices
    sentinel = array_module.iinfo(prices.dtype).max
    sorted_indices = array_module.argsort(
        array_module.where(active, ranked_prices, sentinel)
    )
    sorted_prices = prices[sorted_indices]
    sorted_active = active[sorted_indices]
    first_at_level = array_module.concatenate(
        (array_module.asarray([True]), sorted_prices[1:] != sorted_prices[:-1])
    )
    level_index = array_module.cumsum(
        array_module.logical_and(sorted_active, first_at_level)
    ) - 1
    selected = array_module.logical_and(sorted_active, level_index < level_limit)
    return selected[array_module.argsort(sorted_indices)]


def _passive_fifo_head_mask(
    orders: RestingOrderBatch,
    active: jax.Array | np.ndarray,
    *,
    direction: int,
    array_module,
) -> jax.Array | np.ndarray:
    """Return the single passive-best FIFO head without materializing all rows."""
    if direction == 0:
        sentinel_price = array_module.iinfo(orders.absolute_price.dtype).max
        best_price = array_module.min(
            array_module.where(active, orders.absolute_price, sentinel_price)
        )
    else:
        sentinel_price = array_module.iinfo(orders.absolute_price.dtype).min
        best_price = array_module.max(
            array_module.where(active, orders.absolute_price, sentinel_price)
        )
    at_best = array_module.logical_and(active, orders.absolute_price == best_price)
    sentinel_time = array_module.iinfo(orders.time_s.dtype).max
    best_time_s = array_module.min(
        array_module.where(at_best, orders.time_s, sentinel_time)
    )
    at_best_second = array_module.logical_and(at_best, orders.time_s == best_time_s)
    best_time_ns = array_module.min(
        array_module.where(at_best_second, orders.time_ns, sentinel_time)
    )
    fifo = array_module.logical_and(at_best_second, orders.time_ns == best_time_ns)
    first_index = array_module.argmax(fifo)
    return array_module.logical_and(
        array_module.arange(active.shape[0]) == first_index,
        fifo,
    )


def _materialize_reference(
    orders: RestingOrderBatch,
    *,
    index: int,
    mid_price: int,
    tick_size: int,
) -> SelectedReference | None:
    absolute_price = int(np.asarray(orders.absolute_price[index]))
    relative_price, remainder = divmod(absolute_price - mid_price, tick_size)
    if remainder:
        return None
    remaining = int(np.asarray(orders.remaining_size[index]))
    return SelectedReference(
        live_order_id=int(np.asarray(orders.live_order_id[index])),
        fields=ReferenceFields(
            price_ref=relative_price,
            size_ref=min(remaining, SIZE_REFERENCE_CAP),
            time_s_ref=int(np.asarray(orders.time_s[index])),
            time_ns_ref=int(np.asarray(orders.time_ns[index])),
        ),
    )


@struct.dataclass
class PersistentEligibility:
    """Event-specific physical candidate slots for one rollout trajectory.

    ``delete_candidates`` and ``cancel_candidates`` are indexed by
    ``[direction, physical_slot]``.  Execute has one candidate per direction,
    represented by its physical FIFO-head slot.  Counts make event and
    direction availability constant-time between accepted replays.
    """

    delete_candidates: jax.Array
    cancel_candidates: jax.Array
    delete_counts: jax.Array
    cancel_counts: jax.Array
    execute_head_slots: jax.Array
    eligible_level_limit: Optional[int] = struct.field(pytree_node=False)

    @classmethod
    def initialize(
        cls,
        state: RolloutStepState,
        *,
        eligible_level_limit: Optional[int],
    ) -> "PersistentEligibility":
        """Scan the initial live book once to establish eligible slots."""
        if eligible_level_limit is not None and eligible_level_limit <= 0:
            raise ValueError("eligible_level_limit must be positive")
        if state.live_orders is None:
            return cls(
                delete_candidates=jnp.zeros((2, 0), dtype=bool),
                cancel_candidates=jnp.zeros((2, 0), dtype=bool),
                delete_counts=jnp.zeros((2,), dtype=jnp.int32),
                cancel_counts=jnp.zeros((2,), dtype=jnp.int32),
                execute_head_slots=jnp.full((2,), -1, dtype=jnp.int32),
                eligible_level_limit=eligible_level_limit,
            )
        orders = tuple(_orders_for_direction(state, direction) for direction in (0, 1))
        if orders[0].absolute_price.shape != orders[1].absolute_price.shape:
            raise ValueError("reference eligibility requires equal side capacity")
        side_states = tuple(
            _build_side(
                side_orders,
                direction=direction,
                eligible_level_limit=eligible_level_limit,
            )
            for direction, side_orders in enumerate(orders)
        )
        return cls(
            delete_candidates=jnp.stack(
                tuple(side_state[0] for side_state in side_states)
            ),
            cancel_candidates=jnp.stack(
                tuple(side_state[1] for side_state in side_states)
            ),
            delete_counts=jnp.asarray(
                [side_state[2] for side_state in side_states], dtype=jnp.int32
            ),
            cancel_counts=jnp.asarray(
                [side_state[3] for side_state in side_states], dtype=jnp.int32
            ),
            execute_head_slots=jnp.asarray(
                [side_state[4] for side_state in side_states], dtype=jnp.int32
            ),
            eligible_level_limit=eligible_level_limit,
        )

    def event_available(self, event_type: int) -> tuple[bool, bool]:
        """Return per-direction availability from this eligibility snapshot."""
        if event_type == 1:
            return (True, True)
        if event_type == 2:
            return tuple(bool(np.asarray(count > 0)) for count in self.cancel_counts)
        if event_type == 3:
            return tuple(bool(np.asarray(count > 0)) for count in self.delete_counts)
        if event_type == 4:
            return tuple(
                bool(np.asarray(slot >= 0)) for slot in self.execute_head_slots
            )
        raise ValueError(f"unsupported reference event_type: {event_type}")

    def event_mask(self) -> tuple[bool, bool, bool, bool]:
        """Return Add, Cancel, Delete, Execute availability in model value order."""
        return (
            True,
            any(self.event_available(2)),
            any(self.event_available(3)),
            any(self.event_available(4)),
        )

    def candidate_mask(self, *, event_type: int, direction: int) -> jax.Array:
        """Return physical eligible slots for one given event and direction."""
        if direction not in (0, 1):
            raise ValueError(f"invalid reference direction: {direction}")
        if event_type == 2:
            return self.cancel_candidates[direction]
        if event_type == 3:
            return self.delete_candidates[direction]
        if event_type == 4:
            slot = int(np.asarray(self.execute_head_slots[direction]))
            return jnp.arange(self.delete_candidates.shape[1]) == slot
        if event_type == 1:
            return jnp.zeros_like(self.delete_candidates[direction], dtype=bool)
        raise ValueError(f"unsupported reference event_type: {event_type}")

    def after_replay(
        self,
        *,
        event_type: int,
        direction: int,
        changed_slot: int,
        post_replay_state: RolloutStepState,
    ) -> "PersistentEligibility":
        """Apply one accepted replay's changed slot to this persistent state."""
        if direction not in (0, 1):
            raise ValueError(f"invalid reference direction: {direction}")
        if event_type not in (1, 2, 3, 4):
            raise ValueError(f"unsupported reference event_type: {event_type}")
        orders = _orders_for_direction(post_replay_state, direction)
        capacity = int(orders.absolute_price.shape[0])
        if changed_slot < 0 or changed_slot >= capacity:
            raise ValueError(
                f"changed_slot {changed_slot} is outside order capacity {capacity}"
            )
        if self.eligible_level_limit is not None:
            return self._rebuild_side(orders, direction=direction)
        (
            delete_candidates,
            cancel_candidates,
            delete_counts,
            cancel_counts,
            execute_head_slots,
        ) = _update_uncapped_eligibility(
            self.delete_candidates,
            self.cancel_candidates,
            self.delete_counts,
            self.cancel_counts,
            self.execute_head_slots,
            orders.absolute_price,
            orders.remaining_size,
            orders.time_s,
            orders.time_ns,
            orders.is_individual,
            direction,
            changed_slot,
        )
        return self.replace(
            delete_candidates=delete_candidates,
            cancel_candidates=cancel_candidates,
            delete_counts=delete_counts,
            cancel_counts=cancel_counts,
            execute_head_slots=execute_head_slots,
        )

    def _rebuild_side(
        self,
        orders: RestingOrderBatch,
        *,
        direction: int,
    ) -> "PersistentEligibility":
        """Rebuild an affected capped side after a replay changes level rank."""
        delete, cancel, delete_count, cancel_count, execute_head = _build_side(
            orders,
            direction=direction,
            eligible_level_limit=self.eligible_level_limit,
        )
        return self.replace(
            delete_candidates=self.delete_candidates.at[direction].set(delete),
            cancel_candidates=self.cancel_candidates.at[direction].set(cancel),
            delete_counts=self.delete_counts.at[direction].set(delete_count),
            cancel_counts=self.cancel_counts.at[direction].set(cancel_count),
            execute_head_slots=self.execute_head_slots.at[direction].set(execute_head),
        )


def _build_side(
    orders: RestingOrderBatch,
    *,
    direction: int,
    eligible_level_limit: Optional[int],
) -> tuple[jax.Array, jax.Array, int, int, int]:
    delete = eligible_reference_set(
        orders,
        event_type=3,
        direction=direction,
        mid_price=0,
        tick_size=1,
        eligible_level_limit=eligible_level_limit,
    ).mask
    # The common delete mask is the active top-L universe; cancel only narrows it.
    cancel = jnp.logical_and(delete, orders.remaining_size > 1)
    return (
        delete,
        cancel,
        int(np.asarray(jnp.count_nonzero(delete))),
        int(np.asarray(jnp.count_nonzero(cancel))),
        _execute_head_slot(orders, direction=direction),
    )


@jax.jit
def _update_uncapped_eligibility(
    delete_candidates: jax.Array,
    cancel_candidates: jax.Array,
    delete_counts: jax.Array,
    cancel_counts: jax.Array,
    execute_head_slots: jax.Array,
    absolute_price: jax.Array,
    remaining_size: jax.Array,
    time_s: jax.Array,
    time_ns: jax.Array,
    is_individual: jax.Array,
    direction: jax.Array,
    changed_slot: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Update one uncapped physical slot without host synchronization."""
    active = jnp.logical_and(
        is_individual[changed_slot],
        remaining_size[changed_slot] > 0,
    )
    cancelable = jnp.logical_and(active, remaining_size[changed_slot] > 1)
    old_delete = delete_candidates[direction, changed_slot]
    old_cancel = cancel_candidates[direction, changed_slot]
    current_head = execute_head_slots[direction]

    def rescan_head(_: None) -> jax.Array:
        return _execute_head_slot_from_arrays(
            absolute_price,
            remaining_size,
            time_s,
            time_ns,
            is_individual,
            direction,
        )

    def keep_or_promote_head(_: None) -> jax.Array:
        safe_head = jnp.maximum(current_head, 0)
        changed_outranks = _changed_slot_outranks_head(
            absolute_price,
            time_s,
            time_ns,
            direction=direction,
            changed_slot=changed_slot,
            head_slot=safe_head,
        )
        promoted = jnp.where(
            jnp.logical_and(active, changed_outranks),
            changed_slot,
            current_head,
        )
        return jnp.where(
            current_head >= 0,
            promoted,
            jnp.where(active, changed_slot, -1),
        )

    next_head = jax.lax.cond(
        jnp.logical_and(current_head == changed_slot, jnp.logical_not(active)),
        rescan_head,
        keep_or_promote_head,
        operand=None,
    )
    return (
        delete_candidates.at[direction, changed_slot].set(active),
        cancel_candidates.at[direction, changed_slot].set(cancelable),
        delete_counts.at[direction].add(
            active.astype(delete_counts.dtype) - old_delete.astype(delete_counts.dtype)
        ),
        cancel_counts.at[direction].add(
            cancelable.astype(cancel_counts.dtype)
            - old_cancel.astype(cancel_counts.dtype)
        ),
        execute_head_slots.at[direction].set(next_head),
    )


def _changed_slot_outranks_head(
    absolute_price: jax.Array,
    time_s: jax.Array,
    time_ns: jax.Array,
    *,
    direction: jax.Array,
    changed_slot: jax.Array,
    head_slot: jax.Array,
) -> jax.Array:
    changed_price = absolute_price[changed_slot]
    head_price = absolute_price[head_slot]
    better_price = jnp.where(
        direction == 0,
        changed_price < head_price,
        changed_price > head_price,
    )
    same_price = changed_price == head_price
    earlier_second = time_s[changed_slot] < time_s[head_slot]
    same_second = time_s[changed_slot] == time_s[head_slot]
    earlier_nanosecond = time_ns[changed_slot] < time_ns[head_slot]
    same_nanosecond = time_ns[changed_slot] == time_ns[head_slot]
    earlier_slot = changed_slot < head_slot
    better_time = jnp.logical_or(
        earlier_second,
        jnp.logical_and(
            same_second,
            jnp.logical_or(
                earlier_nanosecond,
                jnp.logical_and(same_nanosecond, earlier_slot),
            ),
        ),
    )
    return jnp.logical_or(better_price, jnp.logical_and(same_price, better_time))


def _execute_head_slot_from_arrays(
    absolute_price: jax.Array,
    remaining_size: jax.Array,
    time_s: jax.Array,
    time_ns: jax.Array,
    is_individual: jax.Array,
    direction: jax.Array,
) -> jax.Array:
    active = jnp.logical_and(is_individual, remaining_size > 0)
    max_price = jnp.iinfo(absolute_price.dtype).max
    min_price = jnp.iinfo(absolute_price.dtype).min
    ask_best = jnp.min(jnp.where(active, absolute_price, max_price))
    bid_best = jnp.max(jnp.where(active, absolute_price, min_price))
    best_price = jnp.where(direction == 0, ask_best, bid_best)
    at_best = jnp.logical_and(active, absolute_price == best_price)
    sentinel_time = jnp.iinfo(time_s.dtype).max
    best_time_s = jnp.min(jnp.where(at_best, time_s, sentinel_time))
    at_best_second = jnp.logical_and(at_best, time_s == best_time_s)
    best_time_ns = jnp.min(jnp.where(at_best_second, time_ns, sentinel_time))
    fifo = jnp.logical_and(at_best_second, time_ns == best_time_ns)
    return jnp.where(jnp.any(fifo), jnp.argmax(fifo), -1)


def _execute_head_slot(orders: RestingOrderBatch, *, direction: int) -> int:
    execute = eligible_reference_set(
        orders,
        event_type=4,
        direction=direction,
        mid_price=0,
        tick_size=1,
    ).mask
    if not bool(np.asarray(jnp.any(execute))):
        return -1
    return int(np.asarray(jnp.argmax(execute)))


def _orders_for_direction(
    state: RolloutStepState,
    direction: int,
) -> RestingOrderBatch:
    if state.live_orders is None:
        raise ValueError("reference selection requires live orders")
    return state.live_orders.resting_orders(direction)
