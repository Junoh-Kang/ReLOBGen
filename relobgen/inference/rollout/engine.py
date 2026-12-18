"""Shared retry and commit orchestration for fully configured one-step methods."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from relobgen.data import preproc
from relobgen.data.book_representation import reference_price_from_best_quotes
from relobgen.inference.alphatrade.orderbook import copy_orderbook
from relobgen.reference_selection.selectors import ReferenceSelector
from relobgen.inference.rollout.replay import observe_step_state, replay_accepted
from relobgen.inference.types import (
    Accepted,
    AttemptRecord,
    OneStepAttemptResult,
    Rejected,
    RolloutProgress,
    RolloutStartState,
    RolloutTiming,
    RolloutTrajectory,
    RolloutWindowResult,
)
from relobgen.tokenization.encoding import Message_Tokenizer, Vocab


OneStepAttempt = Callable[..., OneStepAttemptResult]
EncodeAccepted = Callable[[Any], jax.Array]
ReferenceSelectorFactory = Callable[[], ReferenceSelector]


def _current_mid_price(simulator: Any, previous_mid: int, tick_size: int) -> int:
    ask = int(np.asarray(simulator.get_best_ask()).item())
    bid = int(np.asarray(simulator.get_best_bid()).item())
    if ask > 0 and bid > 0:
        return int(
            np.asarray(
                reference_price_from_best_quotes(ask, bid, tick_size=tick_size)
            ).item()
        )
    if previous_mid >= 0:
        return previous_mid
    if ask < 0 and bid < 0:
        raise ValueError("No valid ask or bid price in order book")
    one_sided_mid = bid + tick_size if ask < 0 else ask - tick_size
    return int((one_sided_mid // tick_size) * tick_size)


def _progress(
    rollout_index: int,
    attempts: list[AttemptRecord] | tuple[AttemptRecord, ...],
    complete_rollouts: int,
    incomplete_rollouts: int,
    status: str,
) -> RolloutProgress:
    accepted = sum(isinstance(attempt.outcome, Accepted) for attempt in attempts)
    return RolloutProgress(
        rollout_index=rollout_index,
        attempted=len(attempts),
        accepted=accepted,
        rejected=len(attempts) - accepted,
        complete_rollouts=complete_rollouts,
        incomplete_rollouts=incomplete_rollouts,
        status=status,
    )


def _run_trajectory(
    start_state: RolloutStartState,
    num_messages: int,
    simulator: Any,
    rng: jax.Array,
    *,
    attempt_one_step: OneStepAttempt,
    reference_selector_factory: Optional[ReferenceSelectorFactory],
    encode_accepted: EncodeAccepted,
    rollout_index: int,
    rollout_l2_levels: int,
    max_candidate_attempts_per_message: int,
    tick_size: int,
    on_progress: Callable[[RolloutProgress], None] | None,
    complete_rollouts: int,
    incomplete_rollouts: int,
    measure_timing: bool,
) -> tuple[RolloutTrajectory, int, float]:
    message_length = Message_Tokenizer.MSG_LEN
    message_context = start_state.message_context.copy()
    book_context = start_state.book_context.copy()
    raw_message_context = start_state.raw_message_context.copy()
    history = start_state.semantic_history
    initial_rng = rng
    remaining = int(num_messages)
    attempts: list[AttemptRecord] = []
    l2_states = []
    mid_price = _current_mid_price(simulator, -1, tick_size)
    attempt_count = 0
    attempt_seconds = 0.0
    reference_selector = None
    selector_initialized = False
    if reference_selector_factory is not None:
        reference_selector = reference_selector_factory()

    while remaining > 0:
        message_accepted = False
        step_state = observe_step_state(
            simulator,
            mid_price=mid_price,
            new_order_id=remaining,
            tick_size=tick_size,
            history=history,
        )
        if reference_selector is not None and not selector_initialized:
            reference_selector = reference_selector.initialize(step_state)
            selector_initialized = True
        for _ in range(max_candidate_attempts_per_message):
            started_at = time.perf_counter() if measure_timing else 0.0
            if reference_selector is None:
                result = attempt_one_step(
                    message_context,
                    book_context,
                    step_state,
                    rng,
                )
            else:
                result = attempt_one_step(
                    message_context,
                    book_context,
                    step_state,
                    rng,
                    reference_selector,
                )
            if measure_timing:
                # Candidate sampling runs asynchronously on accelerator backends.
                # Synchronize its two array outputs before recording a comparable
                # per-attempt wall time, without reintroducing stage profiling.
                jax.block_until_ready(result.candidate.encoded_message)
                jax.block_until_ready(result.next_rng)
                attempt_seconds += time.perf_counter() - started_at
            attempt_count += 1
            rng = result.next_rng
            if isinstance(result.outcome, Rejected):
                attempts.append(
                    AttemptRecord(
                        result.candidate,
                        result.outcome,
                        None,
                        result.validity,
                    )
                )
                message_context = jnp.concatenate(
                    [
                        jnp.full((message_length,), Vocab.NA_TOK),
                        message_context[message_length:],
                    ]
                )
                if on_progress is not None:
                    on_progress(
                        _progress(
                            rollout_index,
                            attempts,
                            complete_rollouts,
                            incomplete_rollouts,
                            "rejected",
                        )
                    )
                continue

            accepted = result.outcome
            message_context = jnp.concatenate(
                [message_context[message_length:], encode_accepted(accepted.message)]
            )
            raw_message_context = jnp.concatenate(
                [raw_message_context[1:], accepted.message.to_raw_array()[None, :]]
            )
            replayed = replay_accepted(
                accepted,
                simulator,
                book_levels=rollout_l2_levels,
            )
            attempts.append(
                AttemptRecord(
                    result.candidate,
                    accepted,
                    replayed,
                    result.validity,
                )
            )
            new_mid = _current_mid_price(simulator, mid_price, tick_size)
            if reference_selector is not None:
                if replayed.changed_slot is None:
                    raise ValueError(
                        "reference selection requires replay to report changed_slot"
                    )
                reference_selector = reference_selector.after_replay(
                    event_type=accepted.message.event_type,
                    direction=accepted.message.direction,
                    changed_slot=replayed.changed_slot,
                    post_replay_state=type(step_state)(
                        mid_price=new_mid,
                        new_order_id=remaining - 1,
                        tick_size=tick_size,
                        best_bid=int(np.asarray(simulator.get_best_bid()).item()),
                        best_ask=int(np.asarray(simulator.get_best_ask()).item()),
                        history=history,
                        live_orders=step_state.live_orders,
                    ),
                )
            price_change = jnp.asarray(
                (new_mid - mid_price) // tick_size,
                dtype=jnp.int32,
            )
            l2_states.append(replayed.l2_book_state)
            raw_book = jnp.concatenate(
                [jnp.asarray([price_change]), replayed.l2_book_state]
            ).reshape(1, -1)
            new_book = preproc.transform_L2_state(
                raw_book,
                book_context.shape[-1] - 1,
                tick_size,
            )
            book_context = jnp.concatenate([book_context[1:], new_book])
            if history:
                history = (*history[1:], accepted.message)
            mid_price = new_mid
            remaining -= 1
            message_accepted = True
            if on_progress is not None:
                on_progress(
                    _progress(
                        rollout_index,
                        attempts,
                        complete_rollouts,
                        incomplete_rollouts,
                        "accepted",
                    )
                )
            break
        if not message_accepted:
            break

    l2_book_states = (
        jnp.asarray(l2_states)
        if l2_states
        else jnp.empty((0, rollout_l2_levels * 4), dtype=jnp.int32)
    )
    return (
        RolloutTrajectory(
            message_context=message_context,
            book_context=book_context,
            raw_message_context=raw_message_context,
            l2_book_states=l2_book_states,
            attempts=tuple(attempts),
            initial_rng=initial_rng,
            next_rng=rng,
            status="complete" if remaining == 0 else "incomplete",
        ),
        attempt_count,
        attempt_seconds,
    )


def run_rollouts(
    start_state: RolloutStartState,
    num_messages: int,
    rng: jax.Array,
    *,
    attempt_one_step: OneStepAttempt,
    encode_accepted: EncodeAccepted,
    num_rollouts: int,
    max_candidate_attempts_per_message: int,
    max_incomplete_rollouts: int,
    rollout_l2_levels: int,
    tick_size: int = 100,
    on_progress: Callable[[RolloutProgress], None] | None = None,
    measure_timing: bool = False,
    reference_selector_factory: Optional[ReferenceSelectorFactory] = None,
) -> RolloutWindowResult:
    """Generate complete trajectories using one fully configured method callable."""
    if num_messages <= 0:
        raise ValueError("num_messages must be positive")
    if num_rollouts <= 0:
        raise ValueError("num_rollouts must be positive")
    if max_candidate_attempts_per_message <= 0:
        raise ValueError("max_candidate_attempts_per_message must be positive")
    if max_incomplete_rollouts < 0:
        raise ValueError("max_incomplete_rollouts must be non-negative")
    if rollout_l2_levels <= 0:
        raise ValueError("rollout_l2_levels must be positive")
    message_rows, remainder = divmod(
        int(start_state.message_context.size),
        Message_Tokenizer.MSG_LEN,
    )
    if (
        remainder
        or message_rows != int(start_state.book_context.shape[0])
        or message_rows != int(start_state.raw_message_context.shape[0])
    ):
        raise ValueError("rollout start contexts must be row-aligned")

    started_at = time.perf_counter() if measure_timing else 0.0
    trajectories: list[RolloutTrajectory] = []
    complete_count = 0
    incomplete_count = 0
    attempt_count = 0
    attempt_seconds = 0.0
    max_trajectories = num_rollouts + max_incomplete_rollouts
    while complete_count < num_rollouts and len(trajectories) < max_trajectories:
        rollout_index = len(trajectories)
        trajectory, trajectory_attempts, trajectory_seconds = _run_trajectory(
            start_state,
            num_messages,
            copy_orderbook(start_state.simulator),
            jax.random.fold_in(rng, rollout_index),
            attempt_one_step=attempt_one_step,
            reference_selector_factory=reference_selector_factory,
            encode_accepted=encode_accepted,
            rollout_index=rollout_index,
            rollout_l2_levels=rollout_l2_levels,
            max_candidate_attempts_per_message=max_candidate_attempts_per_message,
            tick_size=tick_size,
            on_progress=on_progress,
            complete_rollouts=complete_count,
            incomplete_rollouts=incomplete_count,
            measure_timing=measure_timing,
        )
        trajectories.append(trajectory)
        if measure_timing:
            # Include the final simulator/book work of this trajectory in the
            # aggregate rollout wall time.
            jax.block_until_ready(trajectory.l2_book_states)
        attempt_count += trajectory_attempts
        attempt_seconds += trajectory_seconds
        if trajectory.status == "complete":
            complete_count += 1
        else:
            incomplete_count += 1
        if on_progress is not None:
            on_progress(
                _progress(
                    rollout_index,
                    trajectory.attempts,
                    complete_count,
                    incomplete_count,
                    trajectory.status,
                )
            )

    timing = (
        RolloutTiming(
            attempt_count=attempt_count,
            attempt_total_seconds=attempt_seconds,
            rollout_total_seconds=time.perf_counter() - started_at,
        )
        if measure_timing
        else None
    )
    return RolloutWindowResult(
        initial_message_context=start_state.message_context,
        initial_book_context=start_state.book_context,
        initial_raw_message_context=start_state.raw_message_context,
        trajectories=tuple(trajectories),
        status="complete" if complete_count == num_rollouts else "incomplete",
        timing=timing,
    )
