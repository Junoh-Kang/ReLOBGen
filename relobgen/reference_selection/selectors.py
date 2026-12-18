"""Stateful reference-selection policies used by reference-first rollout."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from relobgen.reference_selection.eligibility import (
    PersistentEligibility,
    ReferenceFields,
    RestingOrderBatch,
    SelectedReference,
)
from relobgen.reference_selection.models import (
    CandidateSelectionHead,
    encode_score_reference_tokens,
)
from relobgen.replayability.validity import SIZE_REFERENCE_CAP

if TYPE_CHECKING:
    from relobgen.inference.types import RolloutStepState


TokenProjector = Callable[[jax.Array], jax.Array]


@struct.dataclass
class _ReferenceKeyCache:
    """Immutable, device-resident final selection keys for both book sides."""

    anchor_mid_price: jax.Array
    tick_size: jax.Array
    keys: jax.Array


@dataclass(frozen=True)
class ReferenceSelectionResult:
    """One selected live reference together with its scoring diagnostics."""

    logits: jax.Array
    selected_index: jax.Array
    selected_reference: SelectedReference
    next_rng: jax.Array


class ReferenceSelector:
    """Per-trajectory lifecycle for selecting and updating live references."""

    def initialize(self, state: RolloutStepState) -> "ReferenceSelector":
        return self

    def select(
        self,
        *,
        event_type: int,
        direction: int,
        state: RolloutStepState,
        rng: jax.Array,
        hidden_state: Callable[[], jax.Array],
    ) -> ReferenceSelectionResult:
        raise NotImplementedError

    def _eligibility_for(self, state: RolloutStepState) -> PersistentEligibility:
        raise NotImplementedError

    def eligible_events(
        self,
        state: RolloutStepState,
    ) -> tuple[bool, bool, bool, bool]:
        return self._background_eligibility(state).event_mask()

    def eligible_directions(
        self,
        state: RolloutStepState,
        *,
        event_type: int,
    ) -> tuple[bool, bool]:
        return self._background_eligibility(state).event_available(event_type)

    def eligible_candidates(
        self,
        state: RolloutStepState,
        *,
        event_type: int,
        direction: int,
    ) -> jax.Array:
        return self._background_eligibility(state).candidate_mask(
            event_type=event_type,
            direction=direction,
        )

    def _background_eligibility(self, state: RolloutStepState) -> PersistentEligibility:
        eligibility = self._eligibility_for(state)
        protected = getattr(self, "protected_order_ids", ())
        if not protected:
            return eligibility
        # Level ranks belong to the full live book. Ownership narrows only
        # Cancel/Delete; Execute retains the real FIFO head.
        allowed = jnp.stack([
            ~jnp.isin(_orders_for_direction(state, side).live_order_id,
                      jnp.asarray(protected, dtype=jnp.int32))
            for side in (0, 1)
        ])
        delete = eligibility.delete_candidates & allowed
        cancel = eligibility.cancel_candidates & allowed
        return eligibility.replace(
            delete_candidates=delete, cancel_candidates=cancel,
            delete_counts=jnp.count_nonzero(delete, axis=1),
            cancel_counts=jnp.count_nonzero(cancel, axis=1),
        )

    def permute_slots(self, direction: int, new_to_old) -> "ReferenceSelector":
        """Relocate physical rows without an event, reanchor, or clock change."""
        if direction not in (0, 1):
            raise ValueError("invalid permutation direction")
        eligibility = getattr(self, "eligibility", None)
        if eligibility is None:
            raise ValueError("slot permutation requires initialized eligibility")
        raw_permutation = np.asarray(new_to_old)
        if not np.issubdtype(raw_permutation.dtype, np.integer):
            raise ValueError("slot permutation must contain integers")
        if np.any(raw_permutation < 0) or np.any(raw_permutation >= eligibility.delete_candidates.shape[1]):
            raise ValueError("slot permutation must be a bijection")
        permutation = raw_permutation.astype(np.int32)
        capacity = eligibility.delete_candidates.shape[1]
        if permutation.shape != (capacity,) or not np.array_equal(
            np.sort(permutation), np.arange(capacity)
        ):
            raise ValueError("slot permutation must be a bijection")
        inverse = np.argsort(permutation)
        head = int(np.asarray(eligibility.execute_head_slots[direction]))
        eligibility = eligibility.replace(
            delete_candidates=eligibility.delete_candidates.at[direction].set(
                eligibility.delete_candidates[direction, permutation]),
            cancel_candidates=eligibility.cancel_candidates.at[direction].set(
                eligibility.cancel_candidates[direction, permutation]),
            execute_head_slots=eligibility.execute_head_slots.at[direction].set(
                inverse[head] if head >= 0 else -1),
        )
        changes = {"eligibility": eligibility}
        cache = getattr(self, "cache", None)
        if cache is not None:
            changes["cache"] = cache.replace(
                keys=cache.keys.at[direction].set(cache.keys[direction, permutation]))
        return replace(self, **changes)

    def passive_best_reference(
        self,
        *,
        direction: int,
        state: RolloutStepState,
    ) -> SelectedReference:
        """Return the unique passive FIFO head eligible for an execute event."""
        eligible_mask = self.eligible_candidates(
            state,
            event_type=4,
            direction=direction,
        )
        slots = np.flatnonzero(np.asarray(eligible_mask))
        if len(slots) != 1:
            raise ValueError("execute requires exactly one passive FIFO head")
        return _selected_reference_at_slot(
            _orders_for_direction(state, direction),
            slot=int(slots[0]),
            mid_price=state.mid_price,
            tick_size=state.tick_size,
        )

    def after_replay(
        self,
        *,
        event_type: int,
        direction: int,
        changed_slot: Any,
        post_replay_state: RolloutStepState,
    ) -> "ReferenceSelector":
        return self


@dataclass(frozen=True)
class UniformReferenceSelector(ReferenceSelector):
    """Uniform logits over the shared persistent physical candidate slots."""

    eligible_level_limit: Optional[int] = None
    eligibility: Optional[PersistentEligibility] = None
    protected_order_ids: tuple[int, ...] = ()

    def initialize(self, state: RolloutStepState) -> "UniformReferenceSelector":
        if self.eligibility is not None:
            raise ValueError("reference selector eligibility is already initialized")
        return replace(
            self,
            eligibility=PersistentEligibility.initialize(
                state,
                eligible_level_limit=self.eligible_level_limit,
            ),
        )

    def _eligibility_for(self, state: RolloutStepState) -> PersistentEligibility:
        if self.eligibility is not None:
            return self.eligibility
        return PersistentEligibility.initialize(
            state,
            eligible_level_limit=self.eligible_level_limit,
        )

    def select(
        self,
        *,
        event_type: int,
        direction: int,
        state: RolloutStepState,
        rng: jax.Array,
        hidden_state: Callable[[], jax.Array],
    ) -> ReferenceSelectionResult:
        del hidden_state
        orders = _orders_for_direction(state, direction)
        eligible_mask = self.eligible_candidates(
            state,
            event_type=event_type,
            direction=direction,
        )
        if not bool(np.asarray(jnp.any(eligible_mask))):
            raise ValueError("cannot sample an empty eligible reference set")
        logits = jnp.where(eligible_mask, 0.0, -jnp.inf)[None, :]
        rng, sample_key = jax.random.split(rng)
        selected_index = jax.random.categorical(sample_key, logits, axis=-1)
        selected = _selected_reference_at_slot(
            orders,
            slot=int(np.asarray(selected_index[0])),
            mid_price=state.mid_price,
            tick_size=state.tick_size,
        )
        return ReferenceSelectionResult(
            logits=logits,
            selected_index=selected_index,
            selected_reference=selected,
            next_rng=rng,
        )

    def after_replay(
        self,
        *,
        event_type: int,
        direction: int,
        changed_slot: Any,
        post_replay_state: RolloutStepState,
    ) -> "UniformReferenceSelector":
        if self.eligibility is None:
            raise ValueError("reference selector eligibility is not initialized")
        return replace(
            self,
            eligibility=self.eligibility.after_replay(
                event_type=event_type,
                direction=direction,
                changed_slot=int(np.asarray(changed_slot)),
                post_replay_state=post_replay_state,
            ),
        )


@dataclass(frozen=True)
class SelectionHeadReferenceSelector(ReferenceSelector):
    """Cached-key categorical selector with shared head parameters."""

    head: CandidateSelectionHead
    params: Any
    encoding: Mapping[str, Any]
    project_tokens: TokenProjector
    anchor_mid_price: Optional[int] = None
    cache: Optional[_ReferenceKeyCache] = None
    eligible_level_limit: Optional[int] = None
    eligibility: Optional[PersistentEligibility] = None
    protected_order_ids: tuple[int, ...] = ()
    top_k: int = -1
    reanchor_interval: int = -1
    accepted_messages_since_anchor: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.top_k, int)
            or isinstance(self.top_k, bool)
            or self.top_k == 0
            or self.top_k < -1
        ):
            raise ValueError("top_k must be -1 or a positive integer")
        if (
            not isinstance(self.reanchor_interval, int)
            or isinstance(self.reanchor_interval, bool)
            or self.reanchor_interval == 0
            or self.reanchor_interval < -1
        ):
            raise ValueError("reanchor_interval must be -1 or a positive integer")

    def initialize(self, state: RolloutStepState) -> "SelectionHeadReferenceSelector":
        if self.cache is not None or self.eligibility is not None:
            raise ValueError("reference selector cache is already initialized")
        return replace(
            self,
            cache=_initialize_reference_key_cache(
                state,
                head=self.head,
                params=self.params,
                encoding=self.encoding,
                project_tokens=self.project_tokens,
                anchor_mid_price=self.anchor_mid_price,
            ),
            eligibility=PersistentEligibility.initialize(
                state,
                eligible_level_limit=self.eligible_level_limit,
            ),
            accepted_messages_since_anchor=0,
        )

    def _eligibility_for(self, state: RolloutStepState) -> PersistentEligibility:
        if self.eligibility is not None:
            return self.eligibility
        return PersistentEligibility.initialize(
            state,
            eligible_level_limit=self.eligible_level_limit,
        )

    def select(
        self,
        *,
        event_type: int,
        direction: int,
        state: RolloutStepState,
        rng: jax.Array,
        hidden_state: Callable[[], jax.Array],
    ) -> ReferenceSelectionResult:
        if self.cache is None:
            raise ValueError("reference selector cache is not initialized")
        orders = _orders_for_direction(state, direction)
        eligible_mask = self.eligible_candidates(
            state,
            event_type=event_type,
            direction=direction,
        )
        if not bool(np.asarray(jnp.any(eligible_mask))):
            raise ValueError("cannot sample an empty eligible reference set")
        h_t = jnp.asarray(hidden_state())
        if h_t.ndim != 2 or h_t.shape[0] != 1:
            raise ValueError("hidden_state must return shape [1, d_model]")
        delta_mid_ticks = (
            jnp.asarray(state.mid_price) - self.cache.anchor_mid_price
        ) // self.cache.tick_size
        logits = self.head.apply(
            {"params": self.params},
            h_t,
            jnp.asarray([delta_mid_ticks]),
            self.cache.keys[direction][None, :, :],
            eligible_mask[None, :],
            method=self.head.score_cached_keys,
        )
        sampling_logits = _top_k_sampling_logits(
            logits,
            orders.live_order_id,
            top_k=self.top_k,
        )
        rng, sample_key = jax.random.split(rng)
        selected_index = jax.random.categorical(sample_key, sampling_logits, axis=-1)
        selected = _selected_reference_at_slot(
            orders,
            slot=int(np.asarray(selected_index[0])),
            mid_price=state.mid_price,
            tick_size=state.tick_size,
        )
        return ReferenceSelectionResult(logits, selected_index, selected, rng)

    def after_replay(
        self,
        *,
        event_type: int,
        direction: int,
        changed_slot: Any,
        post_replay_state: RolloutStepState,
    ) -> "SelectionHeadReferenceSelector":
        if self.cache is None or self.eligibility is None:
            raise ValueError("reference selector cache is not initialized")
        eligibility = self.eligibility.after_replay(
            event_type=event_type,
            direction=direction,
            changed_slot=int(np.asarray(changed_slot)),
            post_replay_state=post_replay_state,
        )
        pending_count = self.accepted_messages_since_anchor + 1
        if self.reanchor_interval > 0 and pending_count >= self.reanchor_interval:
            cache = _initialize_reference_key_cache(
                post_replay_state,
                head=self.head,
                params=self.params,
                encoding=self.encoding,
                project_tokens=self.project_tokens,
            )
            # Complete asynchronous device work before publishing new coordinates.
            jax.block_until_ready((cache, eligibility))
            return replace(
                self,
                cache=cache,
                eligibility=eligibility,
                accepted_messages_since_anchor=0,
            )
        return replace(
            self,
            cache=_update_reference_key_cache(
                self.cache,
                event_type=event_type,
                direction=direction,
                changed_slot=int(np.asarray(changed_slot)),
                post_replay_orders=_orders_for_direction(
                    post_replay_state,
                    direction,
                ),
                head=self.head,
                params=self.params,
                encoding=self.encoding,
                project_tokens=self.project_tokens,
            ),
            eligibility=eligibility,
            accepted_messages_since_anchor=(
                pending_count if self.reanchor_interval > 0 else 0
            ),
        )


def _top_k_sampling_logits(
    logits: jax.Array,
    candidate_ids: jax.Array,
    *,
    top_k: int,
) -> jax.Array:
    """Keep the highest-scored reference candidates for categorical sampling."""
    if top_k == -1 or top_k >= logits.shape[-1]:
        return logits
    ranked = jnp.lexsort((jnp.asarray(candidate_ids), -logits[0]))
    selected_slots = ranked[:top_k]
    top_k_mask = jnp.zeros_like(logits, dtype=bool).at[0, selected_slots].set(True)
    return jnp.where(top_k_mask, logits, -jnp.inf)


def _initialize_reference_key_cache(
    state: RolloutStepState,
    *,
    head: CandidateSelectionHead,
    params: Any,
    encoding: Mapping[str, Any],
    project_tokens: TokenProjector,
    anchor_mid_price: Optional[int] = None,
) -> _ReferenceKeyCache:
    """Encode both fixed simulator sides once against this trajectory's anchor."""
    ask_orders = _orders_for_direction(state, 0)
    bid_orders = _orders_for_direction(state, 1)
    if ask_orders.absolute_price.shape != bid_orders.absolute_price.shape:
        raise ValueError("reference key cache requires equal fixed capacity on both sides")
    resolved_anchor_mid_price = jnp.asarray(
        state.mid_price if anchor_mid_price is None else anchor_mid_price,
        dtype=jnp.int32,
    )
    tick_size = jnp.asarray(state.tick_size, dtype=jnp.int32)
    orders = (ask_orders, bid_orders)
    tokens = jnp.stack(
        [
            encode_score_reference_tokens(
                order.absolute_price,
                order.remaining_size,
                order.time_s,
                order.time_ns,
                anchor_mid_price=resolved_anchor_mid_price,
                tick_size=state.tick_size,
                encoding=encoding,
            )
            for order in orders
        ]
    )
    token_states = project_tokens(tokens)
    keys = head.apply(
        {"params": params},
        token_states,
        method=head.encode_order_keys,
    )
    return _ReferenceKeyCache(
        anchor_mid_price=resolved_anchor_mid_price,
        tick_size=tick_size,
        keys=keys,
    )


def _update_reference_key_cache(
    cache: _ReferenceKeyCache,
    *,
    event_type: int,
    direction: int,
    changed_slot: int,
    post_replay_orders: RestingOrderBatch,
    head: CandidateSelectionHead,
    params: Any,
    encoding: Mapping[str, Any],
    project_tokens: TokenProjector,
) -> _ReferenceKeyCache:
    """Re-encode only the physical slot whose order fields remain live."""
    if direction not in (0, 1):
        raise ValueError(f"invalid reference direction: {direction}")
    capacity = int(post_replay_orders.absolute_price.shape[0])
    if changed_slot < 0 or changed_slot >= capacity:
        raise ValueError(
            f"changed_slot {changed_slot} is outside order capacity {capacity}"
        )
    if event_type not in (1, 2, 3, 4):
        raise ValueError(f"unsupported reference event_type: {event_type}")
    if event_type == 3:
        return cache
    if event_type == 4 and not bool(
        np.asarray(
            jnp.logical_and(
                post_replay_orders.is_individual[changed_slot],
                post_replay_orders.remaining_size[changed_slot] > 0,
            )
        )
    ):
        return cache
    return _encode_slot(
        cache,
        direction=direction,
        slot=changed_slot,
        orders=post_replay_orders,
        head=head,
        params=params,
        encoding=encoding,
        project_tokens=project_tokens,
    )


def _selected_reference_at_slot(
    orders: RestingOrderBatch,
    *,
    slot: int,
    mid_price: int,
    tick_size: int,
) -> SelectedReference:
    absolute_price, remaining_size, live_order_id, time_s, time_ns = (
        int(np.asarray(value[slot]))
        for value in (
            orders.absolute_price,
            orders.remaining_size,
            orders.live_order_id,
            orders.time_s,
            orders.time_ns,
        )
    )
    relative_price, remainder = divmod(absolute_price - mid_price, tick_size)
    if remainder:
        raise ValueError("selected resting order is outside the tick grid")
    return SelectedReference(
        live_order_id=live_order_id,
        fields=ReferenceFields(
            price_ref=relative_price,
            size_ref=min(remaining_size, SIZE_REFERENCE_CAP),
            time_s_ref=time_s,
            time_ns_ref=time_ns,
        ),
    )


def _orders_for_direction(state: RolloutStepState, direction: int) -> RestingOrderBatch:
    if state.live_orders is None:
        raise ValueError("reference selection requires live orders")
    return state.live_orders.resting_orders(direction)


def _encode_slot(
    cache: _ReferenceKeyCache,
    *,
    direction: int,
    slot: int,
    orders: RestingOrderBatch,
    head: CandidateSelectionHead,
    params: Any,
    encoding: Mapping[str, Any],
    project_tokens: TokenProjector,
) -> _ReferenceKeyCache:
    tokens = encode_score_reference_tokens(
        orders.absolute_price[slot],
        orders.remaining_size[slot],
        orders.time_s[slot],
        orders.time_ns[slot],
        anchor_mid_price=cache.anchor_mid_price,
        tick_size=int(np.asarray(cache.tick_size)),
        encoding=encoding,
    )
    token_states = project_tokens(tokens[None, None, :])
    key = head.apply(
        {"params": params},
        token_states,
        method=head.encode_order_keys,
    )[0, 0]
    return cache.replace(keys=cache.keys.at[direction, slot].set(key))
