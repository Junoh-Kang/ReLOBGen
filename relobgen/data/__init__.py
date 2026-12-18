"""Data preprocessing and dataloading APIs for relobgen."""

from __future__ import annotations

__all__ = [
    "Datasets",
    "LOBSTER",
    "LOBSTER_Dataset",
    "LOBSTER_Sampler",
    "create_lobster_prediction_dataset",
    "create_lobster_train_loader",
    "extract_lobster_orderbook_from_full_book",
    "load_message_df",
    "process_book",
    "process_book_files",
    "process_live_order_files",
    "process_message_files",
    "preprocess_live_order_messages",
    "RestingOrderSnapshots",
    "reconstruct_lobster_orderbook",
    "transform_L2_state",
]

_EXPORT_MODULES = {
    "Datasets": "relobgen.data.dataloading",
    "create_lobster_prediction_dataset": "relobgen.data.dataloading",
    "create_lobster_train_loader": "relobgen.data.dataloading",
    "LOBSTER": "relobgen.data.lobster_dataset",
    "LOBSTER_Dataset": "relobgen.data.lobster_dataset",
    "LOBSTER_Sampler": "relobgen.data.lobster_dataset",
    "extract_lobster_orderbook_from_full_book": "relobgen.data.databento.message_to_orderbook",
    "load_message_df": "relobgen.data.preproc",
    "process_book": "relobgen.data.preproc",
    "process_book_files": "relobgen.data.preproc",
    "process_live_order_files": "relobgen.data.preproc",
    "process_message_files": "relobgen.data.preproc",
    "preprocess_live_order_messages": "relobgen.data.preproc",
    "RestingOrderSnapshots": "relobgen.data.resting_order_snapshots",
    "reconstruct_lobster_orderbook": "relobgen.data.databento.message_to_orderbook",
    "transform_L2_state": "relobgen.data.preproc",
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    from importlib import import_module

    value = getattr(import_module(_EXPORT_MODULES[name]), name)
    globals()[name] = value
    return value
