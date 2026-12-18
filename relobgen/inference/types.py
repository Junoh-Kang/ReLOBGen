"""Data contracts shared by one-step inference and rollout orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Protocol

import jax
import jax.numpy as jnp

from relobgen.reference_selection.eligibility import RestingOrderBatch
from relobgen.tokenization.decoding import SemanticMessage


class LiveOrderView(Protocol):
    """Read-only live-order queries supplied by the simulator adapter."""

    def volume_at_price(self, side: int, price: int) -> int: ...

    def order_ids(self, side: int) -> tuple[int, ...]: ...

    def remaining_quantity(self, side: int, order_id: int, price: int) -> int: ...

    def resting_orders(self, side: int) -> RestingOrderBatch: ...

    def next_executable_order(self, side: int) -> "LiveOrder | None": ...


@dataclass(frozen=True)
class LiveOrder:
    """The semantic live-order values needed for execution realization."""

    price: int
    quantity: int
    order_id: int


@dataclass(frozen=True)
class RolloutStepState:
    """Read-only simulator state shared by retries at one message boundary."""

    mid_price: int
    new_order_id: int
    tick_size: int
    best_bid: int
    best_ask: int
    history: tuple[SemanticMessage, ...] = ()
    live_orders: LiveOrderView | None = None


@dataclass(frozen=True)
class CandidateValidity:
    """Pre-correction candidate validity assessed against one live state."""

    event_type: Literal["add", "cancel", "delete", "execute"]
    invalid_field: bool
    invalid_reference: bool | None


@dataclass(frozen=True)
class Accepted:
    message: SemanticMessage
    replay_order_id: int
    corrected: bool = False


@dataclass(frozen=True)
class Rejected:
    reason: str


RealizationOutcome = Accepted | Rejected


@dataclass(frozen=True)
class GeneratedCandidate:
    encoded_message: jax.Array
    semantic_message: SemanticMessage


@dataclass(frozen=True)
class OneStepAttemptResult:
    """The immutable result of one method-specific candidate attempt."""

    candidate: GeneratedCandidate
    outcome: RealizationOutcome
    validity: CandidateValidity
    next_rng: jax.Array


@dataclass(frozen=True)
class ReplayStepResult:
    """Observable result of applying one accepted message exactly once."""

    simulator_message: jax.Array
    l2_book_state: jax.Array
    changed_slot: Optional[Any] = None


@dataclass(frozen=True)
class RolloutProgress:
    """Filesystem-independent progress event emitted by rollout."""

    rollout_index: int
    attempted: int
    accepted: int
    rejected: int
    complete_rollouts: int
    incomplete_rollouts: int
    status: str


@dataclass(frozen=True)
class AttemptRecord:
    candidate: GeneratedCandidate
    outcome: RealizationOutcome
    replay: ReplayStepResult | None
    validity: CandidateValidity

    @property
    def corrected(self) -> bool:
        return isinstance(self.outcome, Accepted) and self.outcome.corrected


@dataclass(frozen=True)
class RolloutTiming:
    """Optional aggregate timings for one rollout-window invocation."""

    attempt_count: int
    attempt_total_seconds: float
    rollout_total_seconds: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "attempt_count": self.attempt_count,
            "attempt_total_seconds": round(self.attempt_total_seconds, 6),
            "attempt_mean_seconds": round(
                self.attempt_total_seconds / self.attempt_count
                if self.attempt_count
                else 0.0,
                6,
            ),
            "rollout_total_seconds": round(self.rollout_total_seconds, 6),
        }


@dataclass(frozen=True)
class RolloutTrajectory:
    """One generated multi-message path."""

    message_context: jax.Array
    book_context: jax.Array
    raw_message_context: jax.Array
    l2_book_states: jax.Array
    attempts: tuple[AttemptRecord, ...]
    initial_rng: jax.Array
    next_rng: jax.Array
    status: str

    @property
    def rejected(self) -> int:
        return sum(isinstance(attempt.outcome, Rejected) for attempt in self.attempts)

    @property
    def generated_raw_messages(self) -> jax.Array:
        """Accepted realized raw messages in generation order.

        Unlike ``raw_message_context``, this is not truncated to the model's
        sliding context length.
        """
        rows = [
            attempt.outcome.message.to_raw_array()
            for attempt in self.attempts
            if isinstance(attempt.outcome, Accepted)
        ]
        if not rows:
            return jnp.empty((0, self.raw_message_context.shape[-1]), dtype=jnp.int32)
        return jnp.stack(rows)


@dataclass(frozen=True)
class RolloutStats:
    attempted: int
    accepted: int
    rejected: int


@dataclass(frozen=True)
class RolloutStartState:
    """Aligned model, semantic, and live-order state at one rollout boundary."""

    message_context: jax.Array
    book_context: jax.Array
    raw_message_context: jax.Array
    simulator: Any
    semantic_history: tuple[SemanticMessage, ...] = ()


@dataclass(frozen=True)
class RolloutWindowResult:
    """Generated trajectories sharing one selected starting window."""

    initial_message_context: jax.Array
    initial_book_context: jax.Array
    initial_raw_message_context: jax.Array
    trajectories: tuple[RolloutTrajectory, ...]
    status: str
    timing: RolloutTiming | None = None

    @property
    def stats(self) -> RolloutStats:
        attempts = tuple(
            attempt for trajectory in self.trajectories for attempt in trajectory.attempts
        )
        accepted = sum(isinstance(attempt.outcome, Accepted) for attempt in attempts)
        return RolloutStats(len(attempts), accepted, len(attempts) - accepted)
