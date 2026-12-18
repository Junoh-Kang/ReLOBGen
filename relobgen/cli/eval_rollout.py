"""Evaluate one complete or incomplete canonical rollout run."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shlex
import sys
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from relobgen.evaluation.lob_bench import LobBenchSequence
    from relobgen.evaluation.rollout_metrics import ReferenceTrajectory


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOB_BENCH_REPO = REPO_ROOT / "third_party" / "lob_bench"
DEFAULT_LOB_BENCH_ENV = REPO_ROOT / ".venv-lobbench"
DEFAULT_DIVERGENCE_HORIZON = 100
EVALUATION_KINDS = ("all", "replay", "lob-bench")


@dataclass(frozen=True)
class _EvaluationHeader:
    path: Path
    status: str
    metadata: Mapping[str, Any]
    trajectories: tuple[Mapping[str, Any], ...]
    has_reference: bool


@dataclass(frozen=True)
class _EvaluationTrajectory:
    generated_raw_messages: np.ndarray
    l2_book_states: np.ndarray
    rejected: int
    status: str


@dataclass(frozen=True)
class _EvaluationWindow:
    path: Path
    status: str
    metadata: Mapping[str, Any]
    trajectories: tuple[_EvaluationTrajectory, ...]
    reference: ReferenceTrajectory | None

    @property
    def result(self) -> _EvaluationWindow:
        return self


@dataclass(frozen=True)
class _EvaluationRun:
    path: Path
    windows: tuple[_EvaluationHeader, ...]
    status: str
    metadata: Mapping[str, Any]


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Evaluate one canonical rollout run, including explicit metric "
            "exclusions for incomplete inputs."
        ),
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--eval",
        choices=EVALUATION_KINDS,
        default="all",
        help="evaluation suite to run (default: all)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _load_evaluation_run(run_dir: Path) -> _EvaluationRun:
    from relobgen.inference.rollout.artifact import (
        MANIFEST_NAME,
        discover_rollout_artifacts,
    )

    persisted_headers = discover_rollout_artifacts(run_dir)
    if not persisted_headers:
        raise ValueError(f"rollout collection contains no artifacts: {run_dir}")
    headers = []
    for header in persisted_headers:
        manifest = json.loads(
            (header.path / MANIFEST_NAME).read_text(encoding="utf-8")
        )
        trajectories = manifest.get("trajectories")
        if not isinstance(trajectories, list):
            raise ValueError("rollout artifact trajectories must be a list")
        headers.append(
            _EvaluationHeader(
                path=header.path,
                status=header.status,
                metadata=header.metadata,
                trajectories=tuple(trajectories),
                has_reference=bool(manifest.get("has_reference")),
            )
        )
    return _EvaluationRun(
        path=Path(run_dir),
        windows=tuple(headers),
        status=(
            "complete"
            if all(header.status == "complete" for header in headers)
            else "incomplete"
        ),
        metadata=headers[0].metadata,
    )


def replayability_summary(run: _EvaluationRun) -> dict[str, Any]:
    """Aggregate persisted candidate validity without replaying state."""
    from relobgen.inference.rollout.artifact import _load_validity

    event_types = ("add", "cancel", "delete", "execute")
    counts = {
        event_type: {
            "attempted": 0,
            "invalid_field": 0,
            "invalid_reference": 0,
            "correction": 0,
            "rejection": 0,
        }
        for event_type in event_types
    }
    for window in run.windows:
        for trajectory in window.trajectories:
            for attempt in trajectory["attempts"]:
                status = attempt.get("status")
                validity = _load_validity(attempt, status=status)
                corrected = attempt.get("corrected")
                if not isinstance(corrected, bool):
                    raise ValueError("invalid candidate validity corrected indicator")
                if status == "rejected" and corrected:
                    raise ValueError("rejected rollout attempt cannot be corrected")
                event_counts = counts[validity.event_type]
                event_counts["attempted"] += 1
                event_counts["invalid_field"] += int(validity.invalid_field)
                event_counts["invalid_reference"] += int(
                    validity.invalid_reference is True
                )
                event_counts["correction"] += int(corrected)
                event_counts["rejection"] += int(status == "rejected")
    return {
        "by_generated_event_type": {
            event_type: _replayability_counts_summary(event_type, **counts[event_type])
            for event_type in event_types
        }
    }


def _replayability_counts_summary(
    event_type: str,
    *,
    attempted: int,
    invalid_field: int,
    invalid_reference: int,
    correction: int,
    rejection: int,
) -> dict[str, Any]:
    denominator = attempted
    rate = lambda count: float(count) / denominator if denominator else "N/A"
    summary: dict[str, Any] = {
        "attempted": denominator,
        "invalid_field": {"count": invalid_field, "rate": rate(invalid_field)},
        "correction": {"count": correction, "rate": rate(correction)},
        "rejection": {"count": rejection, "rate": rate(rejection)},
    }
    if event_type == "add":
        summary["invalid_reference"] = {"count": "N/A", "rate": "N/A"}
    else:
        summary["invalid_reference"] = {
            "count": invalid_reference,
            "rate": rate(invalid_reference),
        }
    return summary


def completion_summary(run: _EvaluationRun) -> dict[str, Any]:
    """Describe distinct conditioning windows and their rollout samples."""
    produced_windows = len(run.windows)
    trajectory_statuses = tuple(
        tuple(str(trajectory["status"]) for trajectory in window.trajectories)
        for window in run.windows
    )
    produced_rollouts = sum(len(statuses) for statuses in trajectory_statuses)
    metadata = getattr(run, "metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    rollout_config = metadata.get("rollout_config", {})
    if not isinstance(rollout_config, Mapping):
        rollout_config = {}
    selected_windows = metadata.get("selected_windows", [])
    requested_windows = int(
        rollout_config.get("num_windows")
        or metadata.get("num_windows")
        or (len(selected_windows) if selected_windows else produced_windows)
    )
    requested_windows = max(requested_windows, produced_windows)
    rollouts_per_window = int(
        rollout_config.get("num_rollouts_per_window") or 1
    )
    requested_rollouts = requested_windows * rollouts_per_window
    complete_rollouts = sum(
        status == "complete"
        for statuses in trajectory_statuses
        for status in statuses
    )
    incomplete_rollouts = produced_rollouts - complete_rollouts
    complete_windows = sum(window.status == "complete" for window in run.windows)
    incomplete_windows = produced_windows - complete_windows
    summary = {
        "run_status": run.status,
        "requested_windows": requested_windows,
        "produced_windows": produced_windows,
        "complete_windows": complete_windows,
        "incomplete_windows": incomplete_windows,
        "not_started_windows": requested_windows - produced_windows,
        "requested_rollouts": requested_rollouts,
        "produced_rollouts": produced_rollouts,
        "complete_rollouts": complete_rollouts,
        "incomplete_rollouts": incomplete_rollouts,
        "not_started_rollouts": max(0, requested_rollouts - produced_rollouts),
    }
    if metadata.get("incomplete_reason"):
        summary["incomplete_reason"] = str(metadata["incomplete_reason"])
    if metadata.get("incomplete_window_index") is not None:
        summary["incomplete_window_index"] = int(
            metadata["incomplete_window_index"]
        )
    if metadata.get("incomplete_trajectory_index") is not None:
        summary["incomplete_trajectory_index"] = int(
            metadata["incomplete_trajectory_index"]
        )
    return summary


def _write_summary(output: Path, summary: Mapping[str, Any]) -> Path:
    path = output / "summary.json"
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _manifest_sha256(run: _EvaluationRun) -> str:
    digest = hashlib.sha256()
    for window in run.windows:
        relative_path = window.path.relative_to(run.path)
        digest.update(relative_path.as_posix().encode("utf-8"))
        digest.update((window.path / "manifest.json").read_bytes())
    return digest.hexdigest()


def _rollout_l2_levels(run: _EvaluationRun) -> int:
    metadata = run.metadata if isinstance(run.metadata, Mapping) else {}
    rollout_config = metadata.get("rollout_config", {})
    if not isinstance(rollout_config, Mapping):
        raise ValueError("rollout metadata has no rollout_config")
    levels = rollout_config.get("rollout_l2_levels")
    if not isinstance(levels, int) or isinstance(levels, bool) or levels <= 0:
        raise ValueError("rollout metadata has no positive rollout_l2_levels")
    return levels


def _lob_bench_stock(run: _EvaluationRun) -> str:
    tickers: set[str] = set()
    for window in run.windows:
        selected_window = window.metadata.get("selected_window", {})
        message_file = (
            selected_window.get("message_file")
            if isinstance(selected_window, Mapping)
            else None
        )
        if not isinstance(message_file, str):
            raise ValueError("rollout window has no selected message_file")
        ticker = Path(message_file).parent.name
        if not ticker:
            raise ValueError("rollout window message_file has no ticker directory")
        tickers.add(ticker)
    if len(tickers) != 1:
        raise ValueError("LOB-Bench evaluation requires one ticker per rollout run")
    return tickers.pop()


def _load_evaluation_window(
    header: _EvaluationHeader,
    *,
    include_conditioning: bool,
) -> _EvaluationWindow:
    from relobgen.evaluation.rollout_metrics import ReferenceTrajectory
    from relobgen.inference.rollout.artifact import ARRAYS_NAME

    trajectories = []
    with np.load(header.path / ARRAYS_NAME, allow_pickle=False) as arrays:
        for trajectory_index, entry in enumerate(header.trajectories):
            status = entry.get("status")
            if status not in ("complete", "incomplete"):
                raise ValueError(f"invalid rollout trajectory status: {status!r}")
            attempts = entry.get("attempts")
            if not isinstance(attempts, list):
                raise ValueError("rollout trajectory attempts must be a list")
            prefix = f"trajectory_{trajectory_index}"
            accepted_rows = [
                np.asarray(arrays[f"{prefix}_attempt_{attempt_index}_realized_raw"])
                for attempt_index, attempt in enumerate(attempts)
                if attempt.get("status") == "accepted"
            ]
            accepted = len(accepted_rows)
            rejected = len(attempts) - accepted
            l2_book_states = np.asarray(arrays[f"{prefix}_l2_book_states"])
            if int(l2_book_states.shape[0]) != accepted:
                raise ValueError("trajectory L2 rows do not match accepted attempts")
            raw_messages = (
                np.stack(accepted_rows)
                if accepted_rows
                else np.empty(
                    (0, arrays[f"{prefix}_raw_message_context"].shape[-1]),
                    dtype=np.int32,
                )
            )
            trajectories.append(
                _EvaluationTrajectory(
                    generated_raw_messages=raw_messages,
                    l2_book_states=l2_book_states,
                    rejected=rejected,
                    status=str(status),
                )
            )

        reference = None
        if header.has_reference:
            reference = ReferenceTrajectory(
                raw_messages=np.asarray(arrays["reference_raw_messages"]),
                l2_book_states=np.asarray(arrays["reference_l2_book_states"]),
                initial_l2_book_state=np.asarray(
                    arrays["reference_initial_l2_book_state"]
                ),
                conditioning_raw_messages=(
                    np.asarray(arrays["reference_conditioning_raw_messages"])
                    if include_conditioning
                    and "reference_conditioning_raw_messages" in arrays
                    else None
                ),
                conditioning_l2_book_states=(
                    np.asarray(arrays["reference_conditioning_l2_book_states"])
                    if include_conditioning
                    and "reference_conditioning_l2_book_states" in arrays
                    else None
                ),
            )
    return _EvaluationWindow(
        path=header.path,
        status=header.status,
        metadata=header.metadata,
        trajectories=tuple(trajectories),
        reference=reference,
    )


def _evaluate_first_party(
    windows: Iterable[_EvaluationWindow],
    *,
    data_levels: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]]]:
    from relobgen.evaluation import evaluate_rollouts
    arrays: dict[str, np.ndarray] = {}
    index: dict[str, dict[str, object]] = {}

    from relobgen.inference.rollout.artifact import rollout_window_id

    for window in windows:
        artifact_date, start_idx = rollout_window_id(window.metadata)
        if window.reference is None:
            raise ValueError(
                f"rollout window has no reference trajectory: {window.path}"
            )
        for trajectory_index, trajectory in enumerate(window.trajectories):
            if trajectory.status != "complete":
                continue
            trajectory_result = _EvaluationWindow(
                path=window.path,
                metadata=window.metadata,
                trajectories=(trajectory,),
                status=trajectory.status,
                reference=window.reference,
            )
            evaluated = evaluate_rollouts(
                trajectory_result,
                window.reference,
                data_levels=data_levels,
            )
            for metric_name, value in evaluated.metrics.items():
                key = (
                    f"{artifact_date}_{start_idx:08d}_trajectory_{trajectory_index:04d}"
                    f"__{metric_name}"
                )
                array = np.asarray(value)
                arrays[key] = array
                index[key] = {
                    "date": artifact_date,
                    "start_idx": start_idx,
                    "trajectory_index": trajectory_index,
                    "metric": metric_name,
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                }
    return arrays, index


LobBenchEvaluator = Callable[..., Mapping[str, Any]]


def evaluate_run(
    run_dir: Path,
    *,
    output: Path,
    evaluation: str,
    command: str,
    lob_bench_evaluator: LobBenchEvaluator | None = None,
) -> Path:
    """Evaluate one persisted run into a new immutable evaluation directory."""
    from relobgen.evaluation.lob_bench import (
        lob_bench_sequences,
        run_lob_bench_evaluation,
    )

    run_dir = Path(run_dir)
    output = Path(output)
    if evaluation not in EVALUATION_KINDS:
        raise ValueError(f"unknown evaluation kind: {evaluation}")
    if output.exists():
        raise FileExistsError(f"evaluation output already exists: {output}")

    run = _load_evaluation_run(run_dir)
    output.mkdir(parents=True)
    summary: dict[str, Any] = {
        "schema_version": 3,
        "status": "running",
        "command": command,
        "evaluation": evaluation,
        "run": {
            "path": str(run_dir.resolve()),
            "manifest_sha256": _manifest_sha256(run),
            "status": run.status,
            "window_count": len(run.windows),
        },
        "completion": completion_summary(run),
        "replayability": replayability_summary(run),
    }
    _write_summary(output, summary)

    if run.status != "complete":
        exclusion_reason = "fixed-horizon evaluation requires a complete rollout run"
        summary["first_party"] = (
            {"status": "excluded", "reason": exclusion_reason}
            if evaluation in ("all", "replay")
            else {"status": "not_requested"}
        )
        summary["lob_bench"] = (
            {"status": "excluded", "reason": exclusion_reason}
            if evaluation in ("all", "lob-bench")
            else {"status": "not_requested"}
        )
        summary["status"] = "complete"
        _write_summary(output, summary)
        return output

    try:
        lob_sequences: list[LobBenchSequence] = []

        def evaluation_windows() -> Iterable[_EvaluationWindow]:
            for header in run.windows:
                window = _load_evaluation_window(
                    header,
                    include_conditioning=evaluation in ("all", "lob-bench"),
                )
                if evaluation in ("all", "lob-bench"):
                    lob_sequences.extend(lob_bench_sequences(window))
                yield window

        if evaluation in ("all", "replay"):
            data_levels = _rollout_l2_levels(run)
            arrays, metric_index = _evaluate_first_party(
                evaluation_windows(), data_levels=data_levels
            )
            metric_path = output / "replay_metrics.npz"
            np.savez_compressed(metric_path, **arrays)
            summary["first_party"] = {
                "status": "complete",
                "artifact": metric_path.name,
                "data_levels": data_levels,
                "metrics": metric_index,
            }
        else:
            summary["first_party"] = {"status": "not_requested"}
        _write_summary(output, summary)

        if evaluation in ("all", "lob-bench"):
            if evaluation == "lob-bench":
                for _window in evaluation_windows():
                    pass
            kwargs = {
                "output_dir": output / "lob_bench",
                "repo": DEFAULT_LOB_BENCH_REPO,
                "env": DEFAULT_LOB_BENCH_ENV,
                "stock": _lob_bench_stock(run),
                "model_name": run.path.name,
                "divergence_horizon": DEFAULT_DIVERGENCE_HORIZON,
            }
            if lob_bench_evaluator is not None:
                summary["lob_bench"] = lob_bench_evaluator(
                    lob_sequences, **kwargs
                )
            else:
                lob_bench_result = run_lob_bench_evaluation(
                    lob_sequences, **kwargs
                )
                summary["lob_bench"] = json.loads(
                    lob_bench_result.provenance_path.read_text(encoding="utf-8")
                )
        else:
            summary["lob_bench"] = {"status": "not_requested"}
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_summary(output, summary)
        raise

    summary["status"] = "complete"
    _write_summary(output, summary)
    return output


def run_command(args: argparse.Namespace, *, command: str) -> int:
    output = args.output or (args.run / "evaluation")
    evaluate_run(
        args.run,
        output=output,
        evaluation=args.eval,
        command=command,
    )
    print(f"Evaluation: {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_command(args, command=_shell_command(argv))


def _shell_command(argv: Sequence[str] | None = None) -> str:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    parts = [sys.executable, "-m", "relobgen.cli.eval_rollout", *cli_args]
    return " ".join(shlex.quote(str(part)) for part in parts)


if __name__ == "__main__":
    raise SystemExit(main())
