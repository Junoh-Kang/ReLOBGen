"""Reference-selection models and inference policies."""

from __future__ import annotations

from importlib import import_module


__all__ = [
    "CandidateSelectionHead",
    "BackboneProvenance",
    "OrderHead",
    "QueryHead",
    "ReferenceSelectionResult",
    "ReferenceSelector",
    "SelectionHeadReferenceSelector",
    "SelectionHeadCheckpoint",
    "UniformReferenceSelector",
    "encode_score_reference_tokens",
    "exact_chunked_cross_entropy",
    "ReferenceSelectionTrainingConfig",
    "load_selection_head_checkpoint",
    "load_selection_head_selector_factory",
]

_EXPORT_MODULES = {
    "CandidateSelectionHead": ".models",
    "BackboneProvenance": ".checkpointing",
    "OrderHead": ".models",
    "QueryHead": ".models",
    "ReferenceSelectionResult": ".selectors",
    "ReferenceSelector": ".selectors",
    "SelectionHeadReferenceSelector": ".selectors",
    "SelectionHeadCheckpoint": ".checkpointing",
    "UniformReferenceSelector": ".selectors",
    "encode_score_reference_tokens": ".models",
    "exact_chunked_cross_entropy": ".training",
    "ReferenceSelectionTrainingConfig": ".config",
    "load_selection_head_checkpoint": ".checkpointing",
    "load_selection_head_selector_factory": ".checkpointing",
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value
