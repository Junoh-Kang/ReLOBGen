"""One complete baseline candidate attempt without simulator mutation."""

from __future__ import annotations

from typing import Any, Mapping

import jax

from relobgen.configs.token import TokenConfig
from relobgen.inference.onestep.baseline.realization import realize_candidate
from relobgen.inference.onestep.baseline.sampling import sample_candidate
from relobgen.inference.onestep.candidate_validity import (
    assess_candidate,
    finalize_baseline_validity,
)
from relobgen.inference.types import (
    Accepted,
    GeneratedCandidate,
    OneStepAttemptResult,
    RolloutStepState,
)
from relobgen.tokenization.decoding import decode_message


def attempt_one_step(
    message_context,
    book_context,
    step_state: RolloutStepState,
    rng: jax.Array,
    *,
    train_state: Any,
    model: Any,
    batchnorm: bool,
    encoder: Mapping[str, Any],
    token_config: TokenConfig,
    baseline_init: bool = False,
    sample_top_n: int = -1,
) -> OneStepAttemptResult:
    """Sample, assess, and realize one baseline candidate."""
    sampled = sample_candidate(
        message_context,
        book_context,
        train_state,
        model,
        batchnorm,
        encoder,
        rng,
        sample_top_n=sample_top_n,
        token_config=token_config,
        reference_state=step_state,
    )
    decoded = decode_message(sampled.encoded_message, encoder)
    candidate = GeneratedCandidate(sampled.encoded_message, decoded)
    validity = assess_candidate(decoded, step_state)
    outcome = realize_candidate(
        decoded,
        step_state,
        token_config=token_config,
        baseline_init=baseline_init,
    )
    if isinstance(outcome, Accepted):
        validity = finalize_baseline_validity(validity, decoded, outcome)
    return OneStepAttemptResult(
        candidate=candidate,
        outcome=outcome,
        validity=validity,
        next_rng=sampled.next_rng,
    )
