"""LOB prediction models and minimal S5 backend."""

from __future__ import annotations

__all__ = [
    "BatchFullLobPredModel",
    "BatchLobPredModel",
    "BatchPaddedLobPredModel",
    "CandidateSelectionHead",
    "FullLobPredModel",
    "LobBookModel",
    "LobPredModel",
    "MarketGPTModel",
    "OrderHead",
    "PaddedLobPredModel",
    "QueryHead",
    "encode_score_reference_tokens",
]

_EXPORT_MODULES = {
    "BatchFullLobPredModel": "relobgen.models.lob_seq_model",
    "BatchLobPredModel": "relobgen.models.lob_seq_model",
    "BatchPaddedLobPredModel": "relobgen.models.lob_seq_model",
    "CandidateSelectionHead": "relobgen.reference_selection.models",
    "FullLobPredModel": "relobgen.models.lob_seq_model",
    "LobBookModel": "relobgen.models.lob_seq_model",
    "LobPredModel": "relobgen.models.lob_seq_model",
    "MarketGPTModel": "relobgen.models.marketgpt",
    "OrderHead": "relobgen.reference_selection.models",
    "PaddedLobPredModel": "relobgen.models.lob_seq_model",
    "QueryHead": "relobgen.reference_selection.models",
    "encode_score_reference_tokens": "relobgen.reference_selection.models",
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    from importlib import import_module

    value = getattr(import_module(_EXPORT_MODULES[name]), name)
    globals()[name] = value
    return value
