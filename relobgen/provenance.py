"""Provenance for the local LOBS5 training-pipeline port."""

from __future__ import annotations

SOURCE_LOBS5_REPO = "https://github.com/peernagy/LOBS5"
SOURCE_LOBS5_COMMIT = "6997223a4099bd6d96ee5e999c42c1a64622a083"

PORTED_TRAINING_PIPELINE_PATHS = (
    "lob/preproc.py",
    "lob/encoding.py",
    "lob/lobster_dataloader.py",
    "lob/dataloading.py",
    "lob/lob_seq_model.py",
    "lob/train.py",
    "lob/init_train.py",
    "lob/train_helpers.py",
    "lob/validation_helpers.py",
    "s5/layers.py",
    "s5/seq_model.py",
    "s5/ssm.py",
    "s5/ssm_init.py",
)

EXTRACTED_HELPER_SOURCE_PATHS = (
    "s5/dataloading.py:make_data_loader",
    "s5/dataloaders/base.py:DefaultCollateMixin",
    "s5/dataloaders/base.py:SequenceDataset",
    "s5/utils/util.py:str2bool",
)

CLI_DERIVED_FROM_PATHS = (
    "run_train.py",
)

DEFERRED_FROM_PHASE_ONE_PATHS = (
    "lob/inference.py",
    "lob/run_eval.py",
    "lob/evaluation.py",
    "lob/sweep.py",
    "lob/ar_pred.ipynb",
    "lob/book_model.ipynb",
    "lob/impact.ipynb",
    "s5/train.py",
    "s5/train_helpers.py",
    "s5/dataloading.py",
    "s5/dataloaders/base.py",
    "s5/dataloaders/audio.py",
    "s5/dataloaders/basic.py",
    "s5/dataloaders/lra.py",
    "s5/dataloaders/sc.py",
    "s5/utils/permutations.py",
    "AlphaTrade",
)
