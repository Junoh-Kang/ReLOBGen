"""Strict configuration for one rollout experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class RolloutConfig:
    schema_version: int
    checkpoint_directory: Path
    checkpoint_step: int
    num_windows_per_date: int
    num_rollouts_per_window: int
    num_messages_per_rollout: int
    window_seed: int
    generation_seed: int
    rollout_l2_levels: int
    reference_selection: str | None = None
    baseline_init: bool = False
    field_masking: bool | None = None
    eligible_level_limit: int | None = None
    selection_head_checkpoint_directory: Path | None = None
    selection_head_checkpoint_step: int | None = None
    selection_head_top_k: int = -1
    selection_head_reanchor_interval: int = -1

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RolloutConfig":
        if not isinstance(value, Mapping):
            raise ValueError("YAML config must be a mapping at the top level")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown YAML config key: {unknown[0]}")
        required = allowed - {
            "reference_selection",
            "baseline_init",
            "field_masking",
            "eligible_level_limit",
            "selection_head_checkpoint_directory",
            "selection_head_checkpoint_step",
            "selection_head_top_k",
            "selection_head_reanchor_interval",
        }
        missing = sorted(required - set(value))
        if missing:
            raise ValueError(f"missing YAML config key: {missing[0]}")
        if value.get("schema_version") != 6:
            raise ValueError("unsupported schema_version: expected 6")
        has_selection = "reference_selection" in value
        has_masking = "field_masking" in value
        if not has_selection and has_masking:
            raise ValueError(
                "field_masking requires reference_selection"
            )
        values = dict(value)
        checkpoint_directory = values["checkpoint_directory"]
        if not isinstance(checkpoint_directory, (str, Path)) or not str(
            checkpoint_directory
        ).strip():
            raise ValueError("checkpoint_directory must not be empty")
        values["checkpoint_directory"] = Path(values["checkpoint_directory"])
        selection_head_directory = values.get(
            "selection_head_checkpoint_directory"
        )
        if selection_head_directory is not None:
            if not isinstance(selection_head_directory, (str, Path)) or not str(
                selection_head_directory
            ).strip():
                raise ValueError(
                    "selection_head_checkpoint_directory must not be empty"
                )
            values["selection_head_checkpoint_directory"] = Path(
                selection_head_directory
            )
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if not str(self.checkpoint_directory):
            raise ValueError("checkpoint_directory must not be empty")
        for name in (
            "checkpoint_step",
            "num_windows_per_date",
            "num_rollouts_per_window",
            "num_messages_per_rollout",
            "rollout_l2_levels",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("window_seed", "generation_seed"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(self.baseline_init, bool):
            raise ValueError("baseline_init must be boolean")
        if (
            not isinstance(self.selection_head_reanchor_interval, int)
            or isinstance(self.selection_head_reanchor_interval, bool)
            or self.selection_head_reanchor_interval == 0
            or self.selection_head_reanchor_interval < -1
        ):
            raise ValueError("selection_head_reanchor_interval must be -1 or a positive integer")
        if self.reference_selection != "selection_head" and (
            self.selection_head_reanchor_interval != -1
        ):
            raise ValueError("reanchoring options require reference_selection='selection_head'")
        if self.reference_selection is None:
            if self.field_masking is not None:
                raise ValueError("field_masking requires reference_selection")
            if self.eligible_level_limit is not None:
                raise ValueError(
                    "eligible_level_limit requires reference_selection"
                )
        else:
            if self.reference_selection not in {
                "baseline",
                "uniform",
                "selection_head",
            }:
                raise ValueError("unsupported reference_selection")
            if (
                self.reference_selection == "baseline"
                and self.field_masking is not None
            ):
                raise ValueError(
                    "field_masking is unavailable for reference_selection=baseline"
                )
            if self.reference_selection != "baseline" and not isinstance(
                self.field_masking, bool
            ):
                raise ValueError("field_masking must be boolean")
            if (
                self.baseline_init
                and self.reference_selection in {"uniform", "selection_head"}
            ):
                raise ValueError(
                    "baseline_init requires reference_selection='baseline'"
                )
            if self.eligible_level_limit is not None:
                if self.reference_selection not in {"uniform", "selection_head"}:
                    raise ValueError(
                        "eligible_level_limit requires "
                        "reference_selection='uniform' or 'selection_head'"
                    )
                if (
                    not isinstance(self.eligible_level_limit, int)
                    or isinstance(self.eligible_level_limit, bool)
                    or self.eligible_level_limit <= 0
                ):
                    raise ValueError("eligible_level_limit must be a positive integer")
        if self.reference_selection == "selection_head":
            if self.selection_head_checkpoint_directory is None:
                raise ValueError(
                    "selection_head_checkpoint_directory is required for "
                    "reference_selection='selection_head'"
                )
            if (
                not isinstance(self.selection_head_checkpoint_step, int)
                or isinstance(self.selection_head_checkpoint_step, bool)
                or self.selection_head_checkpoint_step <= 0
            ):
                raise ValueError(
                    "selection_head_checkpoint_step must be a positive integer"
                )
            if (
                not isinstance(self.selection_head_top_k, int)
                or isinstance(self.selection_head_top_k, bool)
                or self.selection_head_top_k == 0
                or self.selection_head_top_k < -1
            ):
                raise ValueError(
                    "selection_head_top_k must be -1 or a positive integer"
                )
        elif (
            self.selection_head_checkpoint_directory is not None
            or self.selection_head_checkpoint_step is not None
        ):
            raise ValueError(
                "selection-head checkpoint options require "
                "reference_selection='selection_head'"
            )
        elif self.selection_head_top_k != -1:
            raise ValueError(
                "selection_head_top_k requires reference_selection='selection_head'"
            )

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if self.selection_head_reanchor_interval == -1:
            values.pop("selection_head_reanchor_interval")
        values["checkpoint_directory"] = str(self.checkpoint_directory)
        if not self.baseline_init:
            values.pop("baseline_init")
        if self.selection_head_checkpoint_directory is not None:
            values["selection_head_checkpoint_directory"] = str(
                self.selection_head_checkpoint_directory
            )
        else:
            values.pop("selection_head_checkpoint_directory")
        if self.selection_head_checkpoint_step is None:
            values.pop("selection_head_checkpoint_step")
        if self.reference_selection is None:
            values.pop("reference_selection")
            values.pop("field_masking")
            values.pop("eligible_level_limit")
            values.pop("selection_head_top_k")
        elif self.reference_selection == "baseline":
            values.pop("field_masking")
            values.pop("eligible_level_limit")
            values.pop("selection_head_top_k")
        elif self.reference_selection == "uniform":
            if self.eligible_level_limit is None:
                values.pop("eligible_level_limit")
            values.pop("selection_head_top_k")
        elif self.eligible_level_limit is None:
            values.pop("eligible_level_limit")
        return values
