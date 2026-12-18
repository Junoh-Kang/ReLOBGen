"""Strict configuration for frozen-backbone reference-selection training."""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Optional, TypeVar


_T = TypeVar("_T")


def _section(cls: type[_T], value: Any, name: str) -> _T:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"unknown YAML config key: {name}.{unknown[0]}")
    missing = sorted(
        field.name
        for field in fields(cls)
        if field.default is MISSING
        and field.default_factory is MISSING  # type: ignore[comparison-overlap]
        and field.name not in value
    )
    if missing:
        raise ValueError(f"{name} is missing required values: {', '.join(missing)}")
    values = dict(value)
    for field in fields(cls):
        if field.name in {"directory", "resume_from", "checkpoint_directory"}:
            if values.get(field.name) is not None:
                values[field.name] = Path(values[field.name])
    return cls(**values)


@dataclass(frozen=True)
class BackboneConfig:
    checkpoint_directory: Path
    checkpoint_step: int


@dataclass(frozen=True)
class SelectionHeadConfig:
    d_selection: int = 128
    eligible_level_limit: int = 10


@dataclass(frozen=True)
class TrainingConfig:
    max_train_samples: int
    bsz: int = 256
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    validate_every_train_samples: int = 2_560_000
    checkpoint_every_train_samples: int = 2_560_000


@dataclass(frozen=True)
class RuntimeConfig:
    num_devices: Optional[int] = None
    run_seed: int = 42
    validation_seed: int = 43
    candidate_chunk_size: int = 512
    log_every_steps: int = 100


@dataclass(frozen=True)
class WandbConfig:
    enabled: bool = False
    project: str = "relobgen"
    entity: Optional[str] = None
    directory: Path = Path("wandb")


@dataclass(frozen=True)
class CheckpointConfig:
    directory: Path
    resume_from: Optional[Path] = None
    resume_step: Optional[int] = None


@dataclass(frozen=True)
class ReferenceSelectionTrainingConfig:
    """Run-owned settings; model/data settings come only from the backbone."""

    schema_version: int
    backbone: BackboneConfig
    selection_head: SelectionHeadConfig
    training: TrainingConfig
    runtime: RuntimeConfig
    wandb: WandbConfig
    checkpoint: CheckpointConfig

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ReferenceSelectionTrainingConfig":
        if not isinstance(value, Mapping):
            raise ValueError("YAML config must be a mapping at the top level")
        required = {
            "schema_version",
            "backbone",
            "selection_head",
            "training",
            "runtime",
            "wandb",
            "checkpoint",
        }
        unknown = sorted(set(value) - required)
        missing = sorted(required - set(value))
        if unknown:
            raise ValueError(f"unknown YAML config section: {unknown[0]}")
        if missing:
            raise ValueError("YAML config is missing required sections: " + ", ".join(missing))
        if value["schema_version"] != 1:
            raise ValueError("unsupported schema_version: expected 1")
        config = cls(
            schema_version=1,
            backbone=_section(BackboneConfig, value["backbone"], "backbone"),
            selection_head=_section(SelectionHeadConfig, value["selection_head"], "selection_head"),
            training=_section(TrainingConfig, value["training"], "training"),
            runtime=_section(RuntimeConfig, value["runtime"], "runtime"),
            wandb=_section(WandbConfig, value["wandb"], "wandb"),
            checkpoint=_section(CheckpointConfig, value["checkpoint"], "checkpoint"),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not str(self.backbone.checkpoint_directory):
            raise ValueError("backbone.checkpoint_directory must not be empty")
        _positive_int(self.backbone.checkpoint_step, "backbone.checkpoint_step")
        _positive_int(self.selection_head.d_selection, "selection_head.d_selection")
        _positive_int(
            self.selection_head.eligible_level_limit,
            "selection_head.eligible_level_limit",
        )
        for name in (
            "bsz",
            "max_train_samples",
            "validate_every_train_samples",
            "checkpoint_every_train_samples",
        ):
            _positive_int(getattr(self.training, name), f"training.{name}")
        if self.training.bsz > 499:
            raise ValueError("training.bsz cannot exceed the 499 anchor positions")
        if self.training.max_train_samples % self.training.bsz:
            raise ValueError("training.max_train_samples must be divisible by training.bsz")
        for name in ("learning_rate", "min_learning_rate", "weight_decay"):
            value = getattr(self.training, name)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"training.{name} must be non-negative")
        if self.training.learning_rate <= 0:
            raise ValueError("training.learning_rate must be positive")
        if not 0 < self.training.warmup_ratio < 1:
            raise ValueError("training.warmup_ratio must be between zero and one")
        if self.training.min_learning_rate > self.training.learning_rate:
            raise ValueError("training.min_learning_rate cannot exceed training.learning_rate")
        if self.runtime.num_devices is not None:
            _positive_int(self.runtime.num_devices, "runtime.num_devices")
        for name in ("run_seed", "validation_seed"):
            value = getattr(self.runtime, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"runtime.{name} must be a non-negative integer")
        _positive_int(self.runtime.candidate_chunk_size, "runtime.candidate_chunk_size")
        _positive_int(self.runtime.log_every_steps, "runtime.log_every_steps")
        if self.wandb.project != "relobgen":
            raise ValueError("wandb.project must be relobgen")
        if not str(self.checkpoint.directory):
            raise ValueError("checkpoint.directory must not be empty")
        has_resume_from = self.checkpoint.resume_from is not None
        has_resume_step = self.checkpoint.resume_step is not None
        if has_resume_from != has_resume_step:
            raise ValueError("checkpoint.resume_from and checkpoint.resume_step are required together")
        if has_resume_step:
            _positive_int(self.checkpoint.resume_step, "checkpoint.resume_step")

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value

        return convert(asdict(self))


def _positive_int(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
