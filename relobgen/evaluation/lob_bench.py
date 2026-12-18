"""Adapter for running the external fast LOB-Bench evaluation in memory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from relobgen.inference.rollout.artifact import LoadedRolloutArtifact


SCHEMA_VERSION = 3
IN_MEMORY_PAYLOAD_SCHEMA_VERSION = 1
PERSISTED_DATE_TIME_PERIOD = "persisted-window-dates"


@dataclass(frozen=True)
class LobBenchSequence:
    """One real/generated/conditioning sequence triplet for LOB-Bench."""

    real_messages: np.ndarray
    real_orderbook: np.ndarray
    generated_messages: np.ndarray
    generated_orderbook: np.ndarray
    conditioning_messages: np.ndarray
    conditioning_orderbook: np.ndarray
    date: str
    real_id: int | None = None
    gen_id: int | None = None


@dataclass(frozen=True)
class LobBenchEvaluation:
    """Completed external evaluation and its inspectable result index."""

    output_dir: Path
    provenance_path: Path
    commit: str
    results: dict[str, tuple[Path, ...]]


CommandRunner = Callable[
    [Sequence[str], Path, bytes | None], subprocess.CompletedProcess[str | bytes]
]


class LobBenchExecutionError(RuntimeError):
    """Raised when the external benchmark cannot complete its full contract."""


def _validate_pair(messages: np.ndarray, book: np.ndarray, *, label: str) -> None:
    messages_array = np.asarray(messages)
    book_array = np.asarray(book)
    if messages_array.ndim != 2 or messages_array.shape[1] < 10:
        raise ValueError(
            f"{label} raw messages must have shape (N, >=10), "
            f"got {messages_array.shape}"
        )
    if book_array.ndim != 2 or book_array.shape[1] < 40:
        raise ValueError(
            f"{label} orderbook must have shape (N, >=40), "
            f"got {book_array.shape}"
        )
    if len(messages_array) == 0:
        raise ValueError(f"{label} sequence must not be empty")
    if len(messages_array) != len(book_array):
        raise ValueError(
            f"{label} message/book lengths differ: "
            f"{len(messages_array)} != {len(book_array)}"
        )


def _validate_sequences(sequences: Sequence[LobBenchSequence]) -> None:
    if not sequences:
        raise ValueError("at least one rollout window is required for LOB-Bench")
    for index, sequence in enumerate(sequences):
        _validate_pair(
            sequence.real_messages,
            sequence.real_orderbook,
            label=f"window {index} real",
        )
        _validate_pair(
            sequence.generated_messages,
            sequence.generated_orderbook,
            label=f"window {index} generated",
        )
        _validate_pair(
            sequence.conditioning_messages,
            sequence.conditioning_orderbook,
            label=f"window {index} conditioning",
        )


def _sequence_coordinates(
    sequences: Sequence[LobBenchSequence],
) -> tuple[tuple[int, int], ...]:
    """Resolve LOB-Bench coordinates, retaining legacy enumerate behavior."""
    explicit = [
        sequence.real_id is not None or sequence.gen_id is not None
        for sequence in sequences
    ]
    if any(explicit) and not all(explicit):
        raise ValueError("LOB-Bench sequences must either all specify IDs or none")
    if not any(explicit):
        return tuple((index, 0) for index, _sequence in enumerate(sequences))

    coordinates: list[tuple[int, int]] = []
    for sequence in sequences:
        if sequence.real_id is None or sequence.gen_id is None:
            raise ValueError("LOB-Bench sequence requires both real_id and gen_id")
        if (
            not isinstance(sequence.real_id, int)
            or isinstance(sequence.real_id, bool)
            or sequence.real_id < 0
        ):
            raise ValueError("real_id must be a non-negative integer")
        if (
            not isinstance(sequence.gen_id, int)
            or isinstance(sequence.gen_id, bool)
            or sequence.gen_id < 0
        ):
            raise ValueError("gen_id must be a non-negative integer")
        coordinates.append((sequence.real_id, sequence.gen_id))
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("each LOB-Bench (real_id, gen_id) pair must be unique")
    return tuple(coordinates)


def _same_real_sequence(left: LobBenchSequence, right: LobBenchSequence) -> bool:
    return (
        left.date == right.date
        and np.array_equal(left.real_messages, right.real_messages)
        and np.array_equal(left.real_orderbook, right.real_orderbook)
        and np.array_equal(left.conditioning_messages, right.conditioning_messages)
        and np.array_equal(left.conditioning_orderbook, right.conditioning_orderbook)
    )


def _in_memory_payload(
    sequences: Sequence[LobBenchSequence],
    *,
    stock: str,
    model_name: str,
) -> dict[str, object]:
    """Build the portable payload consumed by LOB-Bench-fast's stdin runner."""
    coordinates = _sequence_coordinates(sequences)
    real_sequences: dict[int, LobBenchSequence] = {}
    entries: list[dict[str, object]] = []

    for sequence, (real_id, gen_id) in zip(sequences, coordinates):
        existing = real_sequences.get(real_id)
        if existing is None:
            real_sequences[real_id] = sequence
        elif not _same_real_sequence(existing, sequence):
            raise ValueError(
                "LOB-Bench sequences with the same real_id must share real and "
                "conditioning data"
            )

        sequence_date = sequence.date
        try:
            date.fromisoformat(sequence_date)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "each LOB-Bench sequence needs an ISO date in LobBenchSequence.date"
            ) from exc
        entries.append(
            {
                "date": sequence_date,
                "real_id": real_id,
                "gen_id": gen_id,
                "real_messages": np.asarray(sequence.real_messages),
                "real_orderbook": np.asarray(sequence.real_orderbook),
                "generated_messages": np.asarray(sequence.generated_messages),
                "generated_orderbook": np.asarray(sequence.generated_orderbook),
                "conditioning_messages": np.asarray(sequence.conditioning_messages),
                "conditioning_orderbook": np.asarray(sequence.conditioning_orderbook),
            }
        )

    return {
        "schema_version": IN_MEMORY_PAYLOAD_SCHEMA_VERSION,
        "stock": stock,
        "model_name": model_name,
        "time_period": PERSISTED_DATE_TIME_PERIOD,
        "sequences": tuple(entries),
    }


def _default_runner(
    command: Sequence[str], cwd: Path, input_payload: bytes | None = None
) -> subprocess.CompletedProcess[str | bytes]:
    kwargs: dict[str, object] = {
        "cwd": cwd,
        "check": False,
        "capture_output": True,
    }
    if input_payload is None:
        kwargs["text"] = True
    else:
        kwargs["input"] = input_payload
    return subprocess.run(list(command), **kwargs)  # type: ignore[arg-type]


def _as_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _run_checked(
    command: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    runner: CommandRunner,
    input_payload: bytes | None = None,
) -> subprocess.CompletedProcess[str | bytes]:
    completed = runner(tuple(str(part) for part in command), cwd, input_payload)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"command: {' '.join(str(part) for part in command)}\n"
        f"returncode: {completed.returncode}\n"
        "\n[stdout]\n"
        f"{_as_text(completed.stdout)}\n"
        "[stderr]\n"
        f"{_as_text(completed.stderr)}\n",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise LobBenchExecutionError(
            f"LOB-Bench command failed with exit code {completed.returncode}; "
            f"see {log_path}"
        )
    return completed


def _relative_files(root: Path, pattern: str) -> tuple[Path, ...]:
    return tuple(sorted(path.relative_to(root) for path in root.glob(pattern)))


def _require_results(
    output_dir: Path, *, mode: str, pattern: str
) -> tuple[Path, ...]:
    files = _relative_files(output_dir, pattern)
    if not files:
        raise LobBenchExecutionError(
            f"LOB-Bench reported success but produced no {mode} result ({pattern})"
        )
    return files


def _write_provenance(output_dir: Path, summary: dict[str, object]) -> Path:
    path = output_dir / "lob_bench.json"
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def run_lob_bench_evaluation(
    sequences: Sequence[LobBenchSequence],
    *,
    output_dir: Path,
    repo: Path,
    env: Path,
    stock: str,
    model_name: str,
    divergence_horizon: int = 100,
    runner: CommandRunner | None = None,
) -> LobBenchEvaluation:
    """Execute all LOB-Bench modes in one fast-environment subprocess."""
    sequences = tuple(sequences)
    _validate_sequences(sequences)
    output_dir = Path(output_dir).resolve()
    repo = Path(repo).resolve()
    env = Path(env).resolve()
    python = env / "bin" / "python"
    owned_paths = (
        output_dir / "results",
        output_dir / "logs",
        output_dir / "lob_bench.json",
    )
    existing = [path for path in owned_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "LOB-Bench evaluation output already exists: "
            + ", ".join(str(path) for path in existing)
        )
    required = ("run_bench.py", "impact.py", "in_memory_bench.py")
    if any(not (repo / path).is_file() for path in required):
        raise FileNotFoundError(f"not an in-memory LOB-Bench-fast checkout: {repo}")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"LOB-Bench environment has no executable: {python}")
    if divergence_horizon <= 0:
        raise ValueError("divergence_horizon must be positive")
    run = runner or _default_runner
    payload = _in_memory_payload(
        sequences,
        stock=stock,
        model_name=model_name,
    )
    serialized_payload = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = output_dir / "results"
    logs_dir = output_dir / "logs"

    git_result = _run_checked(
        ("git", f"--git-dir={repo / '.git'}", "rev-parse", "HEAD"),
        cwd=repo,
        log_path=logs_dir / "git-rev-parse.log",
        runner=run,
    )
    commit = _as_text(git_result.stdout).strip()
    if not commit:
        raise LobBenchExecutionError("could not determine the LOB-Bench git commit")

    in_memory_command = (
        str(python),
        str(repo / "in_memory_bench.py"),
        "--stock",
        stock,
        "--time_period",
        PERSISTED_DATE_TIME_PERIOD,
        "--save_dir",
        str(results_dir),
        "--model_name",
        model_name,
        "--divergence_horizon",
        str(divergence_horizon),
    )
    base_summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "lob_bench": {
            "repo": str(repo),
            "commit": commit,
            "env": str(env),
            "python": str(python),
        },
        "input": {
            "transport": "stdin-pickle",
            "payload_schema_version": IN_MEMORY_PAYLOAD_SCHEMA_VERSION,
            "model_name": model_name,
            "stock": stock,
            "time_period": PERSISTED_DATE_TIME_PERIOD,
            "sequence_count": len(sequences),
            "real_count": len(
                {real_id for real_id, _gen_id in _sequence_coordinates(sequences)}
            ),
        },
        "commands": {"in_memory": list(in_memory_command)},
    }

    try:
        _run_checked(
            in_memory_command,
            cwd=repo,
            log_path=logs_dir / "in-memory.log",
            runner=run,
            input_payload=serialized_payload,
        )
        results = {
            "unconditional": _require_results(
                output_dir,
                mode="unconditional",
                pattern="results/scores/scores_uncond_*.pkl",
            ),
            "conditional": _require_results(
                output_dir,
                mode="conditional",
                pattern="results/scores/scores_cond_*.pkl",
            ),
            "divergence": _require_results(
                output_dir,
                mode="divergence",
                pattern="results/scores/scores_div_*.pkl",
            ),
            "impact_response": _require_results(
                output_dir,
                mode="impact-response",
                pattern="results/impact/*/*/micro_impact_for_*.pickle",
            ),
        }
    except Exception as exc:
        base_summary["status"] = "failed"
        base_summary["error"] = str(exc)
        _write_provenance(output_dir, base_summary)
        raise

    base_summary["status"] = "complete"
    base_summary["modes"] = {
        mode: {
            "status": "complete",
            "artifacts": [str(path) for path in paths],
        }
        for mode, paths in results.items()
    }
    provenance_path = _write_provenance(output_dir, base_summary)
    return LobBenchEvaluation(
        output_dir=output_dir,
        provenance_path=provenance_path,
        commit=commit,
        results=results,
    )


def lob_bench_sequences(
    window: LoadedRolloutArtifact,
) -> tuple[LobBenchSequence, ...]:
    reference = window.reference
    if reference is None:
        raise ValueError(f"rollout window has no reference trajectory: {window.path}")
    if (
        reference.conditioning_raw_messages is None
        or reference.conditioning_l2_book_states is None
    ):
        raise ValueError(f"rollout window has no conditioning data: {window.path}")
    if window.result.status != "complete":
        raise ValueError(f"rollout window is incomplete: {window.path}")
    from relobgen.inference.rollout.artifact import rollout_window_id

    artifact_date, start_idx = rollout_window_id(window.metadata)
    real_id = int.from_bytes(
        hashlib.sha256(f"{artifact_date}:{start_idx}".encode("utf-8")).digest()[:8],
        "big",
    )
    sequences = []
    for trajectory_index, trajectory in enumerate(window.result.trajectories):
        if trajectory.status != "complete":
            continue
        generated_rows = int(trajectory.l2_book_states.shape[0])
        if generated_rows == 0:
            raise ValueError(
                f"rollout trajectory has no accepted messages: "
                f"{window.path}#{trajectory_index}"
            )
        sequences.append(
            LobBenchSequence(
                real_messages=np.asarray(reference.raw_messages),
                real_orderbook=np.asarray(reference.l2_book_states),
                generated_messages=np.asarray(trajectory.generated_raw_messages),
                generated_orderbook=np.asarray(trajectory.l2_book_states)[
                    -generated_rows:
                ],
                conditioning_messages=np.asarray(
                    reference.conditioning_raw_messages
                ),
                conditioning_orderbook=np.asarray(
                    reference.conditioning_l2_book_states
                ),
                date=artifact_date,
                real_id=real_id,
                gen_id=trajectory_index,
            )
        )
    return tuple(sequences)


def evaluate_lob_bench(
    windows: Sequence[LoadedRolloutArtifact],
    output_dir: Path,
    *,
    repo: Path,
    env: Path,
    stock: str = "GOOG",
    model_name: str = "s5",
    divergence_horizon: int = 100,
    runner: CommandRunner | None = None,
) -> Mapping[str, Any]:
    """Evaluate complete canonical rollout windows with all LOB-Bench modes."""
    evaluation = run_lob_bench_evaluation(
        tuple(
            sequence
            for window in windows
            for sequence in lob_bench_sequences(window)
        ),
        output_dir=output_dir,
        repo=repo,
        env=env,
        stock=stock,
        model_name=model_name,
        divergence_horizon=divergence_horizon,
        runner=runner,
    )
    return json.loads(evaluation.provenance_path.read_text(encoding="utf-8"))


__all__ = [
    "LobBenchEvaluation",
    "LobBenchExecutionError",
    "LobBenchSequence",
    "evaluate_lob_bench",
    "lob_bench_sequences",
    "run_lob_bench_evaluation",
]
