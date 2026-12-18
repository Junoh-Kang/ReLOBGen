"""Training APIs for the LOBS5 model."""

from __future__ import annotations

__all__ = [
    "build_parser",
    "create_train_state",
    "cross_entropy_loss",
    "eval_step",
    "init_train_state",
    "load_checkpoint",
    "main",
    "prep_batch",
    "resolve_checkpoint_seed",
    "train",
]

_EXPORT_MODULES = {
    "build_parser": "relobgen.cli.train",
    "init_train_state": "relobgen.training.init_train",
    "load_checkpoint": "relobgen.training.init_train",
    "resolve_checkpoint_seed": "relobgen.training.init_train",
    "main": "relobgen.cli.train",
    "train": "relobgen.training.train",
    "create_train_state": "relobgen.training.train_helpers",
    "cross_entropy_loss": "relobgen.training.train_helpers",
    "eval_step": "relobgen.training.train_helpers",
    "prep_batch": "relobgen.training.train_helpers",
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    from importlib import import_module

    value = getattr(import_module(_EXPORT_MODULES[name]), name)
    globals()[name] = value
    return value
