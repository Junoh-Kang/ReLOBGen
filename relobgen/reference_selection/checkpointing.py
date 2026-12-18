"""Inference loading for separately trained reference-selection heads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Optional

from flax.training import checkpoints
import orbax.checkpoint

from relobgen.reference_selection.models import CandidateSelectionHead
from relobgen.reference_selection.selectors import SelectionHeadReferenceSelector


@dataclass(frozen=True)
class SelectionHeadCheckpoint:
    """Selection-head parameters and the dimensions that define their shape."""

    params: Any
    d_model: int
    d_selection: int
    eligible_level_limit: Optional[int] = None
    backbone: Optional["BackboneProvenance"] = None


@dataclass(frozen=True)
class BackboneProvenance:
    """The small, path-independent identity of the frozen backbone."""

    d_model: int
    checkpoint_step: int
    config_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "d_model": self.d_model,
            "checkpoint_step": self.checkpoint_step,
            "config_sha256": self.config_sha256,
        }


def backbone_config_digest(config: Mapping[str, Any]) -> str:
    """Hash canonical resolved-config JSON, never a checkpoint path or parameters."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_selection_head_checkpoint(
    checkpoint_directory: Path,
    *,
    step: Optional[int] = None,
) -> SelectionHeadCheckpoint:
    """Restore and validate one independently stored selection-head artifact."""
    restored = checkpoints.restore_checkpoint(
        str(checkpoint_directory),
        None,
        step=step,
        orbax_checkpointer=orbax.checkpoint.PyTreeCheckpointer(),
    )
    if not restored:
        raise FileNotFoundError(
            f"no selection-head checkpoint found under {checkpoint_directory}"
        )
    if not isinstance(restored, Mapping):
        raise ValueError("selection-head checkpoint must be a mapping")
    if "params" not in restored:
        raise ValueError("selection-head checkpoint is missing params")
    config = restored.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("selection-head checkpoint config must be a mapping")
    d_model = _positive_dimension(config, "d_model")
    d_selection = _positive_dimension(config, "d_selection")
    eligible_level_limit = config.get("eligible_level_limit")
    if eligible_level_limit is not None:
        eligible_level_limit = _positive_dimension(config, "eligible_level_limit")
    backbone = _backbone_provenance(config.get("backbone"))
    return SelectionHeadCheckpoint(
        params=restored["params"],
        d_model=d_model,
        d_selection=d_selection,
        eligible_level_limit=eligible_level_limit,
        backbone=backbone,
    )


def load_selection_head_selector_factory(
    checkpoint_directory: Path,
    *,
    step: int,
    expected_d_model: int,
    encoding: Mapping[str, Any],
    project_tokens,
    eligible_level_limit: Optional[int] = None,
    expected_backbone: Optional[BackboneProvenance] = None,
    checkpoint: Optional[SelectionHeadCheckpoint] = None,
):
    """Load a compatible selection head and bind its token projector."""
    restored = (
        load_selection_head_checkpoint(checkpoint_directory, step=step)
        if checkpoint is None
        else checkpoint
    )
    if restored.d_model != expected_d_model:
        raise ValueError(
            "selection-head d_model does not match backbone: "
            f"{restored.d_model} != {expected_d_model}"
        )
    if expected_backbone is not None:
        if restored.backbone is None:
            raise ValueError("selection-head checkpoint is missing backbone provenance")
        if restored.backbone != expected_backbone:
            raise ValueError("selection-head backbone provenance does not match rollout backbone")
        if restored.eligible_level_limit is None:
            raise ValueError(
                "selection-head checkpoint is missing eligible_level_limit"
            )
    if eligible_level_limit is None:
        eligible_level_limit = restored.eligible_level_limit
    elif (
        restored.eligible_level_limit is not None
        and eligible_level_limit != restored.eligible_level_limit
    ):
        raise ValueError("rollout eligible_level_limit does not match selection-head checkpoint")
    head = CandidateSelectionHead(
        d_model=restored.d_model,
        d_selection=restored.d_selection,
    )
    return partial(
        SelectionHeadReferenceSelector,
        head=head,
        params=restored.params,
        encoding=encoding,
        project_tokens=project_tokens,
        eligible_level_limit=eligible_level_limit,
    )


def _positive_dimension(config: Mapping[str, Any], name: str) -> int:
    value = config.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"selection-head checkpoint {name} must be a positive integer"
        )
    return value


def _backbone_provenance(value: Any) -> Optional[BackboneProvenance]:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("selection-head checkpoint backbone provenance must be a mapping")
    expected = {"d_model", "checkpoint_step", "config_sha256"}
    if set(value) != expected:
        raise ValueError("selection-head checkpoint backbone provenance has invalid fields")
    digest = value["config_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("selection-head checkpoint backbone config_sha256 must be SHA256")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError("selection-head checkpoint backbone config_sha256 must be SHA256") from exc
    return BackboneProvenance(
        d_model=_positive_dimension(value, "d_model"),
        checkpoint_step=_positive_dimension(value, "checkpoint_step"),
        config_sha256=digest,
    )


def save_selection_head_checkpoint(
    *,
    checkpoint_directory: Path,
    step: int,
    params: Any,
    optimizer: Any,
    config: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
    training: Mapping[str, Any],
    metrics: Mapping[str, Any],
    keep_count: int,
) -> None:
    """Persist inference-compatible head fields plus training-only resume state."""
    checkpoints.save_checkpoint(
        ckpt_dir=str(checkpoint_directory.resolve()),
        target={
            "params": params,
            "optimizer": optimizer,
            "config": dict(config),
            "resolved_config": dict(resolved_config),
            "training": dict(training),
            "metrics": dict(metrics),
        },
        step=step,
        overwrite=True,
        keep=keep_count,
        keep_every_n_steps=1,
        orbax_checkpointer=orbax.checkpoint.PyTreeCheckpointer(),
    )
