"""Deterministic model-facing reference fields for type-1 add messages."""

from __future__ import annotations

import relobgen.tokenization.encoding as encoding
from relobgen.reference_selection.eligibility import ReferenceFields
from relobgen.tokenization.message_factorization import REFERENCE_FIRST


def resolve_add_reference_fields(
) -> ReferenceFields:
    """Return the fixed non-applicable add reference fields."""
    return ReferenceFields(
        price_ref=encoding.NA_VAL,
        size_ref=encoding.NA_VAL,
        time_s_ref=encoding.NA_VAL,
        time_ns_ref=encoding.NA_VAL,
    )


def validate_injected_add_reference(
    message_factorization: str,
    *,
    actual: ReferenceFields,
) -> ReferenceFields | None:
    """Validate the reference-first deterministic add representation."""
    if message_factorization != REFERENCE_FIRST:
        return None
    expected = resolve_add_reference_fields()
    if actual != expected:
        raise ValueError(
            "injected add reference mismatch before replay: "
            f"expected {expected.as_updates()}, got {actual.as_updates()}"
        )
    return expected
