"""Minimal S5 model backend used by the LOBS5 LOB model."""

from __future__ import annotations

__all__ = [
    "S5SSM",
    "SequenceLayer",
    "StackedEncoderModel",
    "init_S5SSM",
    "make_DPLR_HiPPO",
    "masked_meanpool",
]

_EXPORT_MODULES = {
    "SequenceLayer": "relobgen.models.s5.layers",
    "StackedEncoderModel": "relobgen.models.s5.seq_model",
    "masked_meanpool": "relobgen.models.s5.seq_model",
    "S5SSM": "relobgen.models.s5.ssm",
    "init_S5SSM": "relobgen.models.s5.ssm",
    "make_DPLR_HiPPO": "relobgen.models.s5.ssm_init",
}


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    from importlib import import_module

    value = getattr(import_module(_EXPORT_MODULES[name]), name)
    globals()[name] = value
    return value
