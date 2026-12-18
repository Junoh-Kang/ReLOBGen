"""Versioned persistence for canonical rollout results."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np

from relobgen.evaluation.rollout_metrics import ReferenceTrajectory
from relobgen.inference.types import (
    Accepted,
    CandidateValidity,
    AttemptRecord,
    GeneratedCandidate,
    Rejected,
    ReplayStepResult,
    RolloutStats,
    RolloutTrajectory,
    RolloutWindowResult,
)
from relobgen.tokenization.decoding import semantic_message_from_raw


WINDOW_SCHEMA_VERSION = 7
MANIFEST_NAME = "manifest.json"
ARRAYS_NAME = "arrays.npz"


@dataclass(frozen=True)
class LoadedRolloutArtifact:
    path: Path
    result: RolloutWindowResult
    reference: ReferenceTrajectory | None
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class RolloutArtifactHeader:
    path: Path
    status: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class LoadedRolloutCollection:
    path: Path
    windows: tuple[LoadedRolloutArtifact, ...]
    status: str
    stats: RolloutStats


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def save_rollout_artifact(
    result: RolloutWindowResult,
    output_dir: Path,
    *,
    metadata: Mapping[str, Any],
    reference: ReferenceTrajectory | None = None,
) -> Path:
    """Persist a complete or controlled-incomplete rollout result."""
    _require_status(result.status, role="rollout window")
    if not result.trajectories:
        raise ValueError("rollout window must contain at least one trajectory")
    attempted_count = sum(
        len(trajectory.attempts) for trajectory in result.trajectories
    )
    accepted_count = sum(
        isinstance(attempt.outcome, Accepted)
        for trajectory in result.trajectories
        for attempt in trajectory.attempts
    )
    if result.stats != RolloutStats(
        attempted=attempted_count,
        accepted=accepted_count,
        rejected=attempted_count - accepted_count,
    ):
        raise ValueError("rollout window stats do not match attempts")
    target_dir = Path(output_dir)
    if target_dir.exists():
        raise FileExistsError(f"rollout artifact already exists: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir = Path(
        tempfile.mkdtemp(prefix=f".{target_dir.name}.", dir=target_dir.parent)
    )
    arrays: dict[str, np.ndarray] = {}
    trajectory_entries: list[dict[str, Any]] = []
    arrays["initial_message_context"] = np.asarray(result.initial_message_context)
    arrays["initial_book_context"] = np.asarray(result.initial_book_context)
    arrays["initial_raw_message_context"] = np.asarray(
        result.initial_raw_message_context
    )

    for trajectory_index, trajectory in enumerate(result.trajectories):
        _require_status(trajectory.status, role="rollout trajectory")
        accepted_count = sum(
            isinstance(attempt.outcome, Accepted) for attempt in trajectory.attempts
        )
        if int(trajectory.l2_book_states.shape[0]) != accepted_count:
            raise ValueError("trajectory L2 rows do not match accepted attempts")
        prefix = f"trajectory_{trajectory_index}"
        arrays[f"{prefix}_message_context"] = np.asarray(trajectory.message_context)
        arrays[f"{prefix}_book_context"] = np.asarray(trajectory.book_context)
        arrays[f"{prefix}_raw_message_context"] = np.asarray(trajectory.raw_message_context)
        arrays[f"{prefix}_l2_book_states"] = np.asarray(trajectory.l2_book_states)
        arrays[f"{prefix}_initial_rng"] = np.asarray(trajectory.initial_rng)
        arrays[f"{prefix}_next_rng"] = np.asarray(trajectory.next_rng)
        attempt_entries: list[dict[str, Any]] = []
        for attempt_index, attempt in enumerate(trajectory.attempts):
            attempt_prefix = f"{prefix}_attempt_{attempt_index}"
            arrays[f"{attempt_prefix}_generated_tokens"] = np.asarray(
                attempt.candidate.encoded_message
            )
            arrays[f"{attempt_prefix}_generated_raw"] = np.asarray(
                attempt.candidate.semantic_message.to_raw_array()
            )
            validity_entry = {
                "event_type": attempt.validity.event_type,
                "invalid_field": attempt.validity.invalid_field,
                "invalid_reference": attempt.validity.invalid_reference,
                "corrected": attempt.corrected,
            }
            if isinstance(attempt.outcome, Rejected):
                if attempt.corrected:
                    raise ValueError("rejected rollout attempt cannot be corrected")
                attempt_entries.append({"status": "rejected", **validity_entry})
                continue

            accepted = attempt.outcome
            if not isinstance(accepted, Accepted):
                raise TypeError("rollout attempt has an invalid realization outcome")
            arrays[f"{attempt_prefix}_realized_raw"] = np.asarray(
                accepted.message.to_raw_array()
            )
            replay = attempt.replay
            if replay is None:
                raise ValueError("accepted rollout attempt is missing replay data")
            arrays[f"{attempt_prefix}_simulator_message"] = np.asarray(
                replay.simulator_message
            )
            attempt_entries.append(
                {
                    "status": "accepted",
                    "replay_order_id": int(accepted.replay_order_id),
                    **validity_entry,
                }
            )
        trajectory_entries.append(
            {
                "status": trajectory.status,
                "attempts": attempt_entries,
            }
        )

    if reference is not None:
        arrays["reference_raw_messages"] = np.asarray(reference.raw_messages)
        arrays["reference_l2_book_states"] = np.asarray(reference.l2_book_states)
        arrays["reference_initial_l2_book_state"] = np.asarray(
            reference.initial_l2_book_state
        )
        if reference.conditioning_raw_messages is not None:
            arrays["reference_conditioning_raw_messages"] = np.asarray(
                reference.conditioning_raw_messages
            )
        if reference.conditioning_l2_book_states is not None:
            arrays["reference_conditioning_l2_book_states"] = np.asarray(
                reference.conditioning_l2_book_states
            )

    manifest = {
        "artifact_type": "rollout_window",
        "schema_version": WINDOW_SCHEMA_VERSION,
        "status": result.status,
        "stats": {
            "attempted": int(result.stats.attempted),
            "accepted": int(result.stats.accepted),
            "rejected": int(result.stats.rejected),
        },
        "trajectories": trajectory_entries,
        "has_reference": reference is not None,
        "metadata": _jsonable(metadata),
    }
    np.savez_compressed(output_dir / ARRAYS_NAME, **arrays)
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        os.replace(output_dir, target_dir)
    except OSError as exc:
        raise FileExistsError(f"rollout artifact already exists: {target_dir}") from exc
    return target_dir


def load_rollout_artifact(
    artifact_dir: Path,
    *,
    allow_incomplete: bool = False,
) -> LoadedRolloutArtifact:
    """Load and validate one canonical rollout artifact."""
    artifact_dir = Path(artifact_dir)
    manifest = _read_rollout_artifact_manifest(artifact_dir)
    if manifest.get("status") != "complete" and not allow_incomplete:
        raise ValueError(
            "incomplete rollout artifact requires allow_incomplete=True"
        )

    trajectories: list[RolloutTrajectory] = []
    with np.load(artifact_dir / ARRAYS_NAME, allow_pickle=False) as arrays:
        initial_message_context = jnp.asarray(arrays["initial_message_context"])
        initial_book_context = jnp.asarray(arrays["initial_book_context"])
        initial_raw_message_context = jnp.asarray(
            arrays["initial_raw_message_context"]
        )
        for trajectory_index, entry in enumerate(manifest["trajectories"]):
            _require_status(entry.get("status"), role="rollout trajectory")
            prefix = f"trajectory_{trajectory_index}"
            trajectory_l2 = jnp.asarray(arrays[f"{prefix}_l2_book_states"])
            attempts: list[AttemptRecord] = []
            accepted_index = 0
            for attempt_index, attempt_entry in enumerate(entry["attempts"]):
                attempt_prefix = f"{prefix}_attempt_{attempt_index}"
                candidate = GeneratedCandidate(
                    encoded_message=jnp.asarray(
                        arrays[f"{attempt_prefix}_generated_tokens"]
                    ),
                    semantic_message=semantic_message_from_raw(
                        arrays[f"{attempt_prefix}_generated_raw"]
                    ),
                )
                status = attempt_entry.get("status")
                validity = _load_validity(attempt_entry, status=status)
                corrected = attempt_entry.get("corrected")
                if not isinstance(corrected, bool):
                    raise ValueError("invalid candidate validity corrected indicator")
                if status == "rejected":
                    if corrected:
                        raise ValueError("rejected rollout attempt cannot be corrected")
                    attempts.append(
                        AttemptRecord(
                            candidate=candidate,
                            outcome=Rejected(reason="rejected"),
                            replay=None,
                            validity=validity,
                        )
                    )
                    continue
                accepted = Accepted(
                    message=semantic_message_from_raw(
                        arrays[f"{attempt_prefix}_realized_raw"]
                    ),
                    replay_order_id=int(attempt_entry["replay_order_id"]),
                    corrected=corrected,
                )
                replay = ReplayStepResult(
                    simulator_message=jnp.asarray(
                        arrays[f"{attempt_prefix}_simulator_message"]
                    ),
                    l2_book_state=trajectory_l2[accepted_index],
                )
                accepted_index += 1
                attempts.append(
                    AttemptRecord(
                        candidate,
                        accepted,
                        replay,
                        validity,
                    )
                )
            if accepted_index != int(trajectory_l2.shape[0]):
                raise ValueError("trajectory L2 rows do not match accepted attempts")
            trajectories.append(
                RolloutTrajectory(
                    message_context=jnp.asarray(arrays[f"{prefix}_message_context"]),
                    book_context=jnp.asarray(arrays[f"{prefix}_book_context"]),
                    raw_message_context=jnp.asarray(
                        arrays[f"{prefix}_raw_message_context"]
                    ),
                    l2_book_states=trajectory_l2,
                    attempts=tuple(attempts),
                    initial_rng=jnp.asarray(arrays[f"{prefix}_initial_rng"]),
                    next_rng=jnp.asarray(arrays[f"{prefix}_next_rng"]),
                    status=str(entry["status"]),
                )
            )

        reference = None
        if manifest.get("has_reference"):
            reference = ReferenceTrajectory(
                raw_messages=jnp.asarray(arrays["reference_raw_messages"]),
                l2_book_states=jnp.asarray(arrays["reference_l2_book_states"]),
                initial_l2_book_state=jnp.asarray(
                    arrays["reference_initial_l2_book_state"]
                ),
                conditioning_raw_messages=(
                    jnp.asarray(arrays["reference_conditioning_raw_messages"])
                    if "reference_conditioning_raw_messages" in arrays
                    else None
                ),
                conditioning_l2_book_states=(
                    jnp.asarray(arrays["reference_conditioning_l2_book_states"])
                    if "reference_conditioning_l2_book_states" in arrays
                    else None
                ),
            )

    result = RolloutWindowResult(
        initial_message_context=initial_message_context,
        initial_book_context=initial_book_context,
        initial_raw_message_context=initial_raw_message_context,
        trajectories=tuple(trajectories),
        status=str(manifest["status"]),
    )
    if not result.trajectories:
        raise ValueError("rollout window must contain at least one trajectory")
    observed_attempted = sum(
        len(trajectory.attempts) for trajectory in result.trajectories
    )
    observed_accepted = sum(
        1
        for trajectory in result.trajectories
        for attempt in trajectory.attempts
        if isinstance(attempt.outcome, Accepted)
    )
    stats_data = manifest["stats"]
    if (
        observed_attempted != int(stats_data["attempted"])
        or observed_accepted != int(stats_data["accepted"])
        or observed_attempted - observed_accepted != int(stats_data["rejected"])
    ):
        raise ValueError("rollout window stats do not match persisted attempts")
    return LoadedRolloutArtifact(
        path=artifact_dir,
        result=result,
        reference=reference,
        metadata=manifest.get("metadata", {}),
    )


def _read_rollout_artifact_manifest(artifact_dir: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((artifact_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid rollout artifact manifest: {artifact_dir}") from exc
    if manifest.get("artifact_type", "rollout_window") != "rollout_window":
        raise ValueError(f"not a rollout window artifact: {artifact_dir}")
    if manifest.get("schema_version") != WINDOW_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported rollout artifact schema: {manifest.get('schema_version')}"
        )
    _require_status(manifest.get("status"), role="rollout window")
    if not isinstance(manifest.get("metadata", {}), Mapping):
        raise ValueError("rollout artifact metadata must be a mapping")
    return manifest


def rollout_window_id(metadata: Mapping[str, Any]) -> tuple[str, int]:
    """Return the stable (date, start_idx) identity recorded by a v7 leaf."""
    selected = metadata.get("selected_window")
    if not isinstance(selected, Mapping):
        raise ValueError("rollout artifact is missing selected_window provenance")
    artifact_date = selected.get("date")
    if not isinstance(artifact_date, str):
        raise ValueError("rollout artifact selected_window date is invalid")
    try:
        parsed_date = date.fromisoformat(artifact_date)
    except ValueError as exc:
        raise ValueError("rollout artifact selected_window date is invalid") from exc
    if parsed_date.isoformat() != artifact_date:
        raise ValueError("rollout artifact selected_window date is invalid")
    start_idx = selected.get("start_idx")
    if (
        not isinstance(start_idx, int)
        or isinstance(start_idx, bool)
        or start_idx <= 0
    ):
        raise ValueError("rollout artifact selected_window start_idx is invalid")
    return artifact_date, start_idx


def discover_rollout_artifacts(output_dir: Path) -> tuple[RolloutArtifactHeader, ...]:
    """Read v7 leaf headers from an append-only date/start-index collection."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return ()
    if not output_dir.is_dir():
        raise ValueError(f"rollout output is not a directory: {output_dir}")
    if (output_dir / MANIFEST_NAME).exists():
        raise ValueError("run-level rollout manifests are not supported")

    headers: list[RolloutArtifactHeader] = []
    for date_dir in sorted(path for path in output_dir.iterdir() if path.is_dir()):
        if date_dir.name.startswith("."):
            continue
        try:
            parsed_date = date.fromisoformat(date_dir.name)
        except ValueError:
            continue
        if parsed_date.isoformat() != date_dir.name:
            continue
        for leaf_dir in sorted(path for path in date_dir.iterdir() if path.is_dir()):
            if leaf_dir.name.startswith("."):
                continue
            if len(leaf_dir.name) != 8 or not leaf_dir.name.isdecimal():
                raise ValueError(f"invalid rollout leaf directory: {leaf_dir}")
            manifest = _read_rollout_artifact_manifest(leaf_dir)
            artifact_date, start_idx = rollout_window_id(manifest["metadata"])
            if artifact_date != date_dir.name or f"{start_idx:08d}" != leaf_dir.name:
                raise ValueError(
                    "rollout leaf path does not match selected_window provenance: "
                    f"{leaf_dir}"
                )
            headers.append(
                RolloutArtifactHeader(
                    path=leaf_dir,
                    status=str(manifest["status"]),
                    metadata=manifest["metadata"],
                )
            )
    return tuple(headers)


def load_rollout_collection(
    output_dir: Path,
    *,
    allow_incomplete: bool = False,
) -> LoadedRolloutCollection:
    """Load every v7 leaf in one append-only rollout artifact collection."""
    headers = discover_rollout_artifacts(output_dir)
    if not headers:
        raise ValueError(f"rollout collection contains no artifacts: {output_dir}")
    windows = tuple(
        load_rollout_artifact(header.path, allow_incomplete=allow_incomplete)
        for header in headers
    )
    stats = RolloutStats(
        attempted=sum(window.result.stats.attempted for window in windows),
        accepted=sum(window.result.stats.accepted for window in windows),
        rejected=sum(window.result.stats.rejected for window in windows),
    )
    return LoadedRolloutCollection(
        path=Path(output_dir),
        windows=windows,
        status=(
            "complete"
            if all(window.result.status == "complete" for window in windows)
            else "incomplete"
        ),
        stats=stats,
    )


_GENERATION_IDENTITY_KEYS = (
    "checkpoint_directory",
    "checkpoint_step",
    "rollout_config",
    "training_config",
    "alphatrade_commit",
    "simulator_capacity",
    "max_candidate_attempts_per_message",
    "max_incomplete_rollouts_per_window",
)


def rollout_generation_identity(metadata: Mapping[str, Any]) -> dict[str, Any]:
    missing = [key for key in _GENERATION_IDENTITY_KEYS if key not in metadata]
    if missing:
        raise ValueError(f"rollout artifact is missing provenance: {missing[0]}")
    rollout_config = metadata["rollout_config"]
    if not isinstance(rollout_config, Mapping):
        raise ValueError("rollout artifact rollout_config must be a mapping")
    identity = {key: _jsonable(metadata[key]) for key in _GENERATION_IDENTITY_KEYS}
    identity["rollout_config"] = {
        str(key): _jsonable(value)
        for key, value in rollout_config.items()
        if key != "num_windows_per_date"
    }
    return identity


def assert_collection_compatible(
    output_dir: Path,
    *,
    metadata: Mapping[str, Any],
) -> tuple[RolloutArtifactHeader, ...]:
    """Reject appending a leaf with a different generation identity."""
    current_identity = rollout_generation_identity(metadata)
    headers = discover_rollout_artifacts(output_dir)
    for header in headers:
        if rollout_generation_identity(header.metadata) != current_identity:
            raise ValueError(
                "rollout output contains a leaf with incompatible generation "
                f"provenance: {header.path}"
            )
    return headers


def _load_validity(
    entry: Mapping[str, Any], *, status: object
) -> CandidateValidity:
    if status not in ("accepted", "rejected"):
        raise ValueError(f"invalid rollout attempt status: {status!r}")
    event_type = entry.get("event_type")
    if event_type not in ("add", "cancel", "delete", "execute"):
        raise ValueError(f"invalid candidate validity event type: {event_type!r}")
    invalid_field = entry.get("invalid_field")
    invalid_reference = entry.get("invalid_reference")
    if "invalid_reference_without_init_fallback" in entry:
        raise ValueError("unsupported candidate validity indicator")
    if not isinstance(invalid_field, bool):
        raise ValueError("invalid candidate validity invalid_field indicator")
    if event_type == "add":
        if invalid_reference is not None:
            raise ValueError("add candidate validity invalid_reference must be null")
    elif not isinstance(invalid_reference, bool):
        raise ValueError(
            "non-add candidate validity invalid_reference must be boolean"
        )
    return CandidateValidity(
        event_type,
        invalid_field,
        invalid_reference,
    )


def _require_status(status: object, *, role: str) -> None:
    if status not in ("complete", "incomplete"):
        raise ValueError(f"invalid {role} status: {status!r}")
