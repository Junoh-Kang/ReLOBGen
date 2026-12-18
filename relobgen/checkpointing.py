"""Checkpoint persistence for exact sample-based training resume."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from flax import jax_utils
from flax.training import checkpoints
import numpy as np
import orbax.checkpoint

from relobgen.training.progress import TrainingProgress


@dataclass
class ExactResumeState:
    progress: TrainingProgress
    train_rng: Any
    metric_window: Mapping[str, Any]
    validation_manifest_hash: str
    best_val_nll: float
    best_checkpoint_step: int | None
    last_regular_lr: float
    last_ssm_lr: float
    epoch_seed: int
    is_final: bool

    def state_dict(self) -> dict[str, Any]:
        return {
            "progress": self.progress.state_dict(),
            "train_rng": np.asarray(self.train_rng),
            "metric_window": dict(self.metric_window),
            "validation_manifest_hash": self.validation_manifest_hash,
            "best_val_nll": float(self.best_val_nll),
            "best_checkpoint_step": self.best_checkpoint_step,
            "last_regular_lr": float(self.last_regular_lr),
            "last_ssm_lr": float(self.last_ssm_lr),
            "epoch_seed": int(self.epoch_seed),
            "is_final": bool(self.is_final),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "ExactResumeState":
        required = {
            "progress",
            "train_rng",
            "metric_window",
            "validation_manifest_hash",
            "best_val_nll",
            "best_checkpoint_step",
            "last_regular_lr",
            "last_ssm_lr",
            "epoch_seed",
            "is_final",
        }
        missing = sorted(required - set(state))
        if missing:
            raise ValueError(
                "checkpoint is missing exact-resume fields: " + ", ".join(missing)
            )
        return cls(
            progress=TrainingProgress.from_state_dict(state["progress"]),
            train_rng=np.asarray(state["train_rng"], dtype=np.uint32),
            metric_window=dict(state["metric_window"]),
            validation_manifest_hash=str(state["validation_manifest_hash"]),
            best_val_nll=float(state["best_val_nll"]),
            best_checkpoint_step=(
                None
                if state["best_checkpoint_step"] is None
                else int(state["best_checkpoint_step"])
            ),
            last_regular_lr=float(state["last_regular_lr"]),
            last_ssm_lr=float(state["last_ssm_lr"]),
            epoch_seed=int(state["epoch_seed"]),
            is_final=bool(state["is_final"]),
        )


def checkpoint_keep_count(max_train_samples: int, interval: int) -> int:
    return math.ceil(max_train_samples / interval) + 2


def save_training_checkpoint(
    *,
    checkpoint_dir: Path,
    model_state,
    config: Mapping[str, Any],
    train_metrics: Mapping[str, Any],
    validation_metrics: Mapping[str, Any],
    resume_state: ExactResumeState,
    checkpoint_interval: int,
) -> None:
    checkpoints.save_checkpoint(
        ckpt_dir=str(checkpoint_dir.resolve()),
        target={
            "model": jax_utils.unreplicate(model_state),
            "config": dict(config),
            "metrics": {
                "train": dict(train_metrics),
                "validation": dict(validation_metrics),
            },
            "training": resume_state.state_dict(),
        },
        step=resume_state.progress.train_samples_seen,
        overwrite=True,
        keep=checkpoint_keep_count(
            resume_state.progress.max_train_samples,
            checkpoint_interval,
        ),
        keep_every_n_steps=1,
        orbax_checkpointer=orbax.checkpoint.PyTreeCheckpointer(),
    )
