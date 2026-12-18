"""Strict, self-contained schema for training runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping, TypeVar

from relobgen.configs.data import DataConfig
from relobgen.configs.token import TokenConfig

_SUPPORTED_BOOK_REPRESENTATIONS = {"raw_l2"}
S5 = "s5"
MARKETGPT = "marketgpt"
_MASKING_BY_ARCHITECTURE = {S5: {"causal", "random"}, MARKETGPT: {"next_token"}}
_T = TypeVar("_T")


def _section(cls: type[_T], value: Any, name: str) -> _T:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(value) - allowed)
    missing = sorted(allowed - set(value))
    if unknown:
        raise ValueError(f"unknown YAML config key: {name}.{unknown[0]}")
    if missing:
        raise ValueError(f"{name} is missing required values: {', '.join(missing)}")
    values = dict(value)
    for field in fields(cls):
        if field.name in {"dir_name", "directory", "resume_from"} and values[field.name] is not None:
            values[field.name] = Path(values[field.name])
    return cls(**values)


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    use_book_data: bool; use_message_token_input: bool; book_grid_levels: int | None
    context_messages: int; n_message_layers: int; n_book_pre_layers: int
    n_book_post_layers: int; n_layers: int; d_model: int; ssm_size_base: int
    blocks: int; C_init: str; discretization: str; dt_min: float; dt_max: float
    conj_sym: bool; clip_eigs: bool; bidirectional: bool; mode: str
    activation_fn: str; prenorm: bool; batchnorm: bool; bn_momentum: float


@dataclass(frozen=True)
class MarketGPTModelConfig:
    """Message-only MarketGPT baseline; see ``relobgen.models.marketgpt``."""

    architecture: str
    use_book_data: bool; use_message_token_input: bool; book_grid_levels: int | None
    context_messages: int; n_layers: int; d_model: int; n_heads: int
    ffn_multiple_of: int

    @property
    def batchnorm(self) -> bool:
        """MarketGPT has no batch statistics; shared call sites read this S5 flag."""
        return False


def _model_section(value: Any) -> ModelConfig | MarketGPTModelConfig:
    if not isinstance(value, Mapping):
        raise ValueError("model must be a mapping")
    # S5 is the default architecture: configs and checkpoints written before
    # model.architecture existed omit it, and to_dict() omits it again so
    # their digests and rollout provenance stay unchanged.
    architecture = value.get("architecture", S5)
    if architecture == S5:
        return _section(ModelConfig, {**value, "architecture": S5}, "model")
    if architecture == MARKETGPT:
        return _section(MarketGPTModelConfig, value, "model")
    raise ValueError(
        f"model.architecture must be {S5!r} or {MARKETGPT!r}; got {architecture!r}"
    )


@dataclass(frozen=True)
class TrainingConfig:
    masking: str; bsz: int; max_train_samples: int; warmup_ratio: float; lr_min: float
    validate_every_train_samples: int; checkpoint_every_train_samples: int
    val_num_messages: int; ssm_lr_base: float; lr_factor: float; p_dropout: float
    weight_decay: float; opt_config: str; dt_global: bool


@dataclass(frozen=True)
class RuntimeConfig:
    num_devices: int | None; n_data_workers: int; n_cache_files: int
    n_files_shuffle: int; run_seed: int; validation_subset_seed: int
    profile_stages: bool; log_every_steps: int


@dataclass(frozen=True)
class WandbConfig:
    enabled: bool; project: str; entity: str | None; directory: Path


@dataclass(frozen=True)
class CheckpointConfig:
    directory: Path; resume_from: Path | None; resume_step: int | None


@dataclass(frozen=True)
class TrainConfig:
    schema_version: int
    data: DataConfig
    token: TokenConfig
    model: ModelConfig | MarketGPTModelConfig
    training: TrainingConfig
    runtime: RuntimeConfig
    wandb: WandbConfig
    checkpoint: CheckpointConfig

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TrainConfig":
        required = {"schema_version", "data", "token", "model", "training", "runtime", "wandb", "checkpoint"}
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
            data=_section(DataConfig, value["data"], "data"),
            token=_section(TokenConfig, value["token"], "token"),
            model=_model_section(value["model"]),
            training=_section(TrainingConfig, value["training"], "training"),
            runtime=_section(RuntimeConfig, value["runtime"], "runtime"),
            wandb=_section(WandbConfig, value["wandb"], "wandb"),
            checkpoint=_section(CheckpointConfig, value["checkpoint"], "checkpoint"),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.data.book_representation not in _SUPPORTED_BOOK_REPRESENTATIONS:
            raise ValueError(
                "data.book_representation must be raw_l2; "
                f"got {self.data.book_representation!r}"
            )
        if self.data.book_width <= 0 or self.data.tick_size <= 0:
            raise ValueError("data.book_width and data.tick_size must be positive")
        if self.model.context_messages != 500:
            raise ValueError("model.context_messages must be 500 for fixed training accounting")
        if self.model.use_book_data != (self.model.book_grid_levels is not None):
            raise ValueError("model.book_grid_levels must be positive iff model.use_book_data")
        if self.model.book_grid_levels is not None and self.model.book_grid_levels <= 0:
            raise ValueError("model.book_grid_levels must be positive")
        if self.checkpoint.resume_step is not None and self.checkpoint.resume_from is None:
            raise ValueError("checkpoint.resume_step requires checkpoint.resume_from")
        for name in ("bsz", "max_train_samples", "validate_every_train_samples", "checkpoint_every_train_samples", "val_num_messages"):
            if getattr(self.training, name) <= 0:
                raise ValueError(f"training.{name} must be positive")
        if self.runtime.log_every_steps <= 0:
            raise ValueError("runtime.log_every_steps must be positive")
        allowed_masking = _MASKING_BY_ARCHITECTURE[self.model.architecture]
        if self.training.masking not in allowed_masking:
            raise ValueError(
                f"training.masking must be one of {sorted(allowed_masking)} "
                f"for model.architecture={self.model.architecture!r}"
            )
        if self.model.architecture == MARKETGPT:
            self._validate_marketgpt()

    def _validate_marketgpt(self) -> None:
        if self.model.use_book_data:
            raise ValueError("model.architecture=marketgpt is message-only: model.use_book_data must be false")
        if not self.model.use_message_token_input:
            raise ValueError("model.architecture=marketgpt requires model.use_message_token_input")
        for name in ("n_layers", "d_model", "n_heads", "ffn_multiple_of"):
            if getattr(self.model, name) <= 0:
                raise ValueError(f"model.{name} must be positive")
        if self.model.d_model % self.model.n_heads or (self.model.d_model // self.model.n_heads) % 2:
            raise ValueError("model.d_model must split into n_heads even-sized heads")
        if self.training.opt_config != "standard" or self.training.dt_global:
            raise ValueError(
                "model.architecture=marketgpt requires training.opt_config=standard "
                "and training.dt_global=false"
            )

    def with_overrides(self, **sections: Any) -> "TrainConfig":
        return replace(self, **sections)

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Path): return str(value)
            if isinstance(value, dict): return {key: convert(item) for key, item in value.items()}
            return value
        values = convert(asdict(self))
        if self.model.architecture == S5:
            del values["model"]["architecture"]
        return values
