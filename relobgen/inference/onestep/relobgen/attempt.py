"""One complete ReLOBGen candidate attempt without simulator mutation."""

from __future__ import annotations

from typing import Any, Mapping

import jax

from relobgen.configs.token import TokenConfig
from relobgen.inference.onestep.candidate_validity import assess_candidate
from relobgen.inference.onestep.relobgen.realization import realize_candidate
from relobgen.inference.onestep.relobgen.sampling import sample_candidate
from relobgen.reference_selection.selectors import ReferenceSelector
from relobgen.inference.types import (
    GeneratedCandidate,
    OneStepAttemptResult,
    Rejected,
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
    reference_selector: ReferenceSelector,
    field_masking: bool,
    sample_top_n: int = -1,
) -> OneStepAttemptResult:
    """Sample, assess, and realize one ReLOBGen candidate."""
    sampled = sample_candidate(
        message_context,
        book_context,
        train_state,
        model,
        batchnorm,
        encoder,
        rng,
        reference_selector=reference_selector,
        field_masking=field_masking,
        sample_top_n=sample_top_n,
        token_config=token_config,
        reference_state=step_state,
    )
    decoded = decode_message(sampled.encoded_message, encoder)
    candidate = GeneratedCandidate(sampled.encoded_message, decoded)
    validity = assess_candidate(decoded, step_state)
    outcome = (
        Rejected(sampled.rejection_reason)
        if sampled.rejection_reason is not None
        else realize_candidate(
            decoded,
            step_state,
            token_config=token_config,
            selected_reference=sampled.selected_reference,
        )
    )
    return OneStepAttemptResult(
        candidate=candidate,
        outcome=outcome,
        validity=validity,
        next_rng=sampled.next_rng,
    )
