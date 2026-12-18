"""Generate canonical rollout artifacts from a trained checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, timedelta
from functools import partial
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import NamedTuple, Sequence

import numpy as np

from relobgen.configs import RolloutConfig, TrainConfig
from relobgen.data.book_representation import (
    RAW_L2,
    RAW_L2_LEVELS,
    prepare_model_book,
)
from relobgen.data.resting_order_snapshots import RestingOrderSnapshots

_MESSAGE_ONLY_BOOK_GRID_LEVELS = 1


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Generate canonical rollout artifacts from one checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="rollout experiment YAML (schema version 6)",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
        help="append-only rollout artifact collection directory",
    )
    parser.add_argument(
        "--date-from",
        required=True,
        help="inclusive first date to process (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--date-to",
        required=True,
        help="inclusive last date to process (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--simulator-capacity",
        type=int,
        default=2_000,
        help="minimum live-order slots per simulator side",
    )
    parser.add_argument(
        "--max-candidate-attempts-per-message",
        type=int,
        default=100,
        help="candidate safety limit, reset for each target message",
    )
    parser.add_argument(
        "--max-incomplete-rollouts-per-window",
        type=int,
        default=0,
        help="diagnostic incomplete-trajectory limit for each window",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="emit progress after every N candidate attempts",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="record aggregate attempt and rollout timings in artifact metadata",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        import yaml
        with args.config.open(encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        args.rollout_config = RolloutConfig.from_mapping(raw)
    except ModuleNotFoundError:
        parser.error("PyYAML is required to use --config")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return args


class SelectedWindow(NamedTuple):
    date: str
    message_file: Path
    book_file: Path
    start_idx: int
    end_idx: int
    row_count: int


class RolloutCommandResult(NamedTuple):
    decision: str
    output: Path
    artifact_paths: list[Path]
    attempted: int
    accepted: int
    rejected: int


def _resolve_selection_head_eligible_level(rollout_config, checkpoint):
    """Materialize checkpoint-owned L-level before artifact metadata is built."""
    if rollout_config.reference_selection != "selection_head":
        return rollout_config
    checkpoint_level = checkpoint.eligible_level_limit
    if checkpoint_level is None:
        raise ValueError("selection-head checkpoint is missing eligible_level_limit")
    if rollout_config.eligible_level_limit is None:
        return replace(rollout_config, eligible_level_limit=checkpoint_level)
    if rollout_config.eligible_level_limit != checkpoint_level:
        raise ValueError(
            "rollout eligible_level_limit does not match selection-head checkpoint"
        )
    return rollout_config


class _WindowStartCandidates(NamedTuple):
    lower: int
    upper: int
    explicit: np.ndarray | None

    @property
    def count(self) -> int:
        if self.explicit is not None:
            return len(self.explicit)
        return self.upper - self.lower + 1

    def contains(self, start_idx: int) -> bool:
        if self.explicit is not None:
            return bool(np.any(self.explicit == start_idx))
        return self.lower <= start_idx <= self.upper

    def at_offset(self, offset: int) -> int:
        if offset < 0 or offset >= self.count:
            raise IndexError(offset)
        if self.explicit is not None:
            return int(self.explicit[offset])
        return self.lower + offset


class _WindowSource(NamedTuple):
    date: str
    message_file: Path
    book_file: Path
    row_count: int
    total_rows: int
    starts: _WindowStartCandidates


class _DateWindowPicker:
    """Pick unused starts for one date from a deterministic date-local RNG."""

    def __init__(
        self,
        source: _WindowSource,
        *,
        seed: int,
    ) -> None:
        self.source = source
        self.rng = np.random.default_rng(
            np.random.SeedSequence([seed, date.fromisoformat(source.date).toordinal()])
        )
        self.used: set[int] = set()

    @property
    def remaining(self) -> int:
        return self.source.starts.count - sum(
            self.source.starts.contains(start_idx) for start_idx in self.used
        )

    def next(self) -> SelectedWindow:
        if self.remaining <= 0:
            raise StopIteration
        for _ in range(64):
            start_idx = self.source.starts.at_offset(
                int(self.rng.integers(0, self.source.starts.count))
            )
            if start_idx not in self.used:
                return self._select(start_idx)
        for offset in range(self.source.starts.count):
            start_idx = self.source.starts.at_offset(offset)
            if start_idx not in self.used:
                return self._select(start_idx)
        raise StopIteration

    def _select(self, start_idx: int) -> SelectedWindow:
        self.used.add(start_idx)
        return SelectedWindow(
            date=self.source.date,
            message_file=self.source.message_file,
            book_file=self.source.book_file,
            start_idx=start_idx,
            end_idx=start_idx + self.source.total_rows,
            row_count=self.source.row_count,
        )


class _ProgressWriter:
    def __init__(self, *, progress_every: int, artifact_date: str, start_idx: int) -> None:
        self.progress_every = progress_every
        self.artifact_date = artifact_date
        self.start_idx = start_idx

    def __call__(self, event) -> None:
        if event.status not in {"complete", "incomplete", "error"}:
            if event.attempted % self.progress_every:
                return
        payload = {
            "event": "rollout_progress",
            "date": self.artifact_date,
            "start_idx": self.start_idx,
            "rollout_index": event.rollout_index,
            "attempted": event.attempted,
            "accepted": event.accepted,
            "rejected": event.rejected,
            "complete_rollouts": event.complete_rollouts,
            "incomplete_rollouts": event.incomplete_rollouts,
            "status": event.status,
        }
        print(json.dumps(payload, sort_keys=True), flush=True)


def select_random_windows(
    data_root: Path,
    *,
    date_from: str,
    date_to: str,
    context_messages: int,
    rollout_messages: int,
    seed: int,
    start_idx: int | None = None,
    num_windows_per_date: int,
    market_start_s: int | None = None,
    market_end_s: int | None = None,
) -> list[SelectedWindow]:
    if num_windows_per_date <= 0:
        raise ValueError(
            "num_windows_per_date must be positive, "
            f"got {num_windows_per_date}"
        )
    if start_idx is not None and num_windows_per_date != 1:
        raise ValueError("start_idx can only be used with num_windows_per_date=1")
    if (market_start_s is None) != (market_end_s is None):
        raise ValueError("market_start_s and market_end_s must be provided together")
    if market_start_s is not None and market_start_s >= market_end_s:
        raise ValueError("market_start_s must be smaller than market_end_s")

    total_rows = context_messages + rollout_messages
    sources = _window_sources(
        data_root,
        date_from=date_from,
        date_to=date_to,
        total_rows=total_rows,
        context_messages=context_messages,
        market_start_s=market_start_s,
        market_end_s=market_end_s,
    )
    if not sources:
        raise SystemExit(
            "no matching message/book artifacts in configured date range "
            f"{date_from}..{date_to}"
        )
    selected: list[SelectedWindow] = []
    for source in sources:
        if start_idx is not None:
            if not source.starts.contains(start_idx):
                raise SystemExit(
                    f"start_idx {start_idx} is outside the valid rollout range "
                    f"for configured date {source.date}"
                )
            selected.append(
                _DateWindowPicker(source, seed=seed)._select(start_idx)
            )
            continue
        picker = _DateWindowPicker(source, seed=seed)
        if picker.remaining < num_windows_per_date:
            raise SystemExit(
                f"configured date {source.date} has {picker.remaining} available unique "
                f"windows, requires {num_windows_per_date}; "
                f"context_messages={context_messages}, "
                f"rollout_messages={rollout_messages}, "
                f"market_start_s={market_start_s}, market_end_s={market_end_s}"
            )
        selected.extend(picker.next() for _ in range(num_windows_per_date))
    return selected


def _inclusive_dates(date_from: str, date_to: str) -> list[str]:
    start = date.fromisoformat(date_from)
    end = date.fromisoformat(date_to)
    if start > end:
        raise ValueError("date_from must be on or before date_to")
    return [
        (start + timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]


def _window_sources(
    data_root: Path,
    *,
    date_from: str,
    date_to: str,
    total_rows: int,
    context_messages: int,
    market_start_s: int | None,
    market_end_s: int | None,
) -> list[_WindowSource]:
    _inclusive_dates(date_from, date_to)
    pairs_by_date: dict[str, list[tuple[Path, Path]]] = {}
    for message_file, book_file, artifact_date in _message_book_pairs(data_root):
        if date_from <= artifact_date <= date_to:
            pairs_by_date.setdefault(artifact_date, []).append(
                (message_file, book_file)
            )

    sources: list[_WindowSource] = []
    for artifact_date, pairs in sorted(pairs_by_date.items()):
        if len(pairs) != 1:
            raise SystemExit(
                "configured date must have exactly one message/book artifact pair: "
                f"{artifact_date} has {len(pairs)}"
            )
        message_file, book_file = pairs[0]
        resting_order_file = _paired_resting_order_file(message_file)
        if not resting_order_file.is_file():
            raise SystemExit(
                "no matching resting-order snapshot file for message file: "
                f"{message_file}"
            )
        snapshots = RestingOrderSnapshots(resting_order_file)
        row_count = _paired_row_count(message_file, book_file)
        starts = (
            _stored_snapshot_window_starts(
                _candidate_window_starts(
                    message_file,
                    row_count=row_count,
                    total_rows=total_rows,
                    market_start_s=market_start_s,
                    market_end_s=market_end_s,
                ),
                context_messages=context_messages,
                snapshot_stride=snapshots.stride,
                snapshot_count=len(snapshots),
            )
            if row_count > total_rows
            else _WindowStartCandidates(0, -1, None)
        )
        sources.append(
            _WindowSource(
                artifact_date,
                message_file,
                book_file,
                row_count,
                total_rows,
                starts,
            )
        )
    return sources



def _prepare_method_configuration(args, train_config):
    """Resolve checkpoint-owned method settings without loading model weights."""
    rollout_config = args.rollout_config
    from relobgen.inference.alphatrade.path import (
        DEFAULT_ALPHATRADE_ROOT, EXPECTED_ALPHATRADE_COMMIT, prepare_alphatrade_path,
    )
    from relobgen.reference_selection.selectors import UniformReferenceSelector
    from relobgen.training.init_train import runtime_args_from_train_config

    alphatrade_commit = _verify_git_commit(
        DEFAULT_ALPHATRADE_ROOT,
        EXPECTED_ALPHATRADE_COMMIT,
        "AlphaTrade",
    )
    prepare_alphatrade_path()
    checkpoint_args = runtime_args_from_train_config(train_config)
    # Message-only models (MarketGPT) ignore the model-facing book; the engine
    # still maintains one, so keep it at the smallest valid grid.
    model_book_levels = (
        checkpoint_args.book_depth
        if train_config.model.use_book_data
        else _MESSAGE_ONLY_BOOK_GRID_LEVELS
    )
    selection_head_requested = False
    if train_config.token.factorization == "reference_last":
        if rollout_config.reference_selection is not None:
            raise ValueError(
                "reference_selection and field_masking require "
                "token.factorization=reference_first"
            )
        from relobgen.inference.onestep.baseline import attempt_one_step as method_attempt
        method_kwargs: dict[str, object] = {
            "baseline_init": rollout_config.baseline_init,
        }
        reference_selector_factory = None
    elif train_config.token.factorization == "reference_first":
        if rollout_config.reference_selection is None:
            raise ValueError(
                "reference_first rollout requires reference_selection"
            )
        if rollout_config.reference_selection == "baseline":
            from relobgen.inference.onestep.baseline import attempt_one_step as method_attempt
            method_kwargs = {"baseline_init": rollout_config.baseline_init}
            reference_selector_factory = None
        elif rollout_config.reference_selection == "uniform":
            from relobgen.inference.onestep.relobgen import attempt_one_step as method_attempt
            method_kwargs = {
                "field_masking": rollout_config.field_masking,
            }
            reference_selector_factory = partial(
                UniformReferenceSelector,
                eligible_level_limit=rollout_config.eligible_level_limit,
            )
        else:
            from relobgen.inference.onestep.relobgen import attempt_one_step as method_attempt
            method_kwargs = {
                "field_masking": rollout_config.field_masking,
            }
            reference_selector_factory = None
            selection_head_requested = True
    else:
        raise ValueError(
            "unsupported token.factorization for rollout: "
            f"{train_config.token.factorization!r}"
        )

    selection_head_checkpoint = None
    if selection_head_requested:
        from relobgen.reference_selection.checkpointing import (
            load_selection_head_checkpoint,
        )

        selection_head_checkpoint = load_selection_head_checkpoint(
            rollout_config.selection_head_checkpoint_directory,
            step=rollout_config.selection_head_checkpoint_step,
        )
        rollout_config = _resolve_selection_head_eligible_level(
            rollout_config,
            selection_head_checkpoint,
        )
        args.rollout_config = rollout_config

    return dict(
        alphatrade_commit=alphatrade_commit, checkpoint_args=checkpoint_args,
        model_book_levels=model_book_levels, method_attempt=method_attempt,
        method_kwargs=method_kwargs, reference_selector_factory=reference_selector_factory,
        selection_head_requested=selection_head_requested,
        selection_head_checkpoint=selection_head_checkpoint,
    )


def _restore_rollout_model(args, train_config, first_condition_book, preparation):
    """Restore the same model/selector/codec used by ordinary and impact runs."""
    rollout_config = args.rollout_config
    context_messages = train_config.model.context_messages
    from flax import jax_utils
    from relobgen.tokenization.encoding import Message_Tokenizer, Vocab
    from relobgen.tokenization import message_codec
    from relobgen.training.init_train import init_train_state, load_checkpoint

    checkpoint_args = preparation["checkpoint_args"]
    method_attempt = preparation["method_attempt"]
    method_kwargs = preparation["method_kwargs"]
    reference_selector_factory = preparation["reference_selector_factory"]
    selection_head_requested = preparation["selection_head_requested"]
    selection_head_checkpoint = preparation["selection_head_checkpoint"]
    vocab = Vocab()
    state, model_cls = init_train_state(
        checkpoint_args,
        n_classes=vocab.counter,
        seq_len=context_messages * Message_Tokenizer.MSG_LEN,
        book_dim=first_condition_book.shape[1],
        book_seq_len=first_condition_book.shape[0],
    )
    state = jax_utils.unreplicate(state)
    restored = load_checkpoint(
        state,
        str(rollout_config.checkpoint_directory),
        train_config.to_dict(),
        step=rollout_config.checkpoint_step,
    )
    model_state = restored["model"]
    model = model_cls(training=False)
    if selection_head_requested:
        from relobgen.inference.onestep.token_sampling import project_message_tokens
        from relobgen.reference_selection.checkpointing import (
            BackboneProvenance,
            backbone_config_digest,
            load_selection_head_selector_factory,
        )

        project_tokens = partial(
            project_message_tokens,
            train_state=model_state,
            model=model,
            batchnorm=checkpoint_args.batchnorm,
        )
        reference_selector_factory = load_selection_head_selector_factory(
            rollout_config.selection_head_checkpoint_directory,
            step=rollout_config.selection_head_checkpoint_step,
            expected_d_model=checkpoint_args.d_model,
            encoding=vocab.ENCODING,
            project_tokens=project_tokens,
            eligible_level_limit=rollout_config.eligible_level_limit,
            expected_backbone=BackboneProvenance(
                d_model=train_config.model.d_model,
                checkpoint_step=rollout_config.checkpoint_step,
                config_sha256=backbone_config_digest(train_config.to_dict()),
            ),
            checkpoint=selection_head_checkpoint,
        )
        reference_selector_factory = partial(
            reference_selector_factory,
            top_k=rollout_config.selection_head_top_k,
            reanchor_interval=rollout_config.selection_head_reanchor_interval,
        )
    configured_attempt_one_step = partial(
        method_attempt,
        train_state=model_state,
        model=model,
        batchnorm=checkpoint_args.batchnorm,
        encoder=vocab.ENCODING,
        token_config=train_config.token,
        **method_kwargs,
    )
    if reference_selector_factory is not None:
        def attempt_one_step(
            message_context,
            book_context,
            step_state,
            rng,
            reference_selector,
        ):
            return configured_attempt_one_step(
                message_context,
                book_context,
                step_state,
                rng,
                reference_selector=reference_selector,
            )
    else:
        attempt_one_step = configured_attempt_one_step

    def encode_accepted(message):
        return message_codec.encode_model_message(
            message,
            vocab.ENCODING,
            train_config.token,
        )

    return attempt_one_step, encode_accepted, reference_selector_factory


def _initialize_window(args, train_config, selected, snapshots, model_book_levels):
    """Materialize one exact boundary snapshot and aligned input histories."""
    import jax.numpy as jnp
    from relobgen.inference.rollout import initialize_start_state
    from relobgen.tokenization.encoding import Vocab
    from relobgen.tokenization import message_codec
    rollout_config = args.rollout_config
    context_messages = train_config.model.context_messages
    vocab = Vocab()
    if snapshots.depth < rollout_config.rollout_l2_levels:
        raise ValueError(
            "resting-order depth must cover rollout_l2_levels: "
            f"{snapshots.depth} < {rollout_config.rollout_l2_levels}"
        )
    window_raw, window_book = _load_window(selected)
    condition_raw = window_raw[:context_messages]
    reference_raw = window_raw[
        context_messages : context_messages
        + rollout_config.num_messages_per_rollout
    ]
    condition_model_book = prepare_model_book(
        window_book[:context_messages],
        book_grid_levels=model_book_levels,
        tick_size=train_config.data.tick_size,
    )
    observed_l2 = _observed_l2_states(
        window_book,
        levels=rollout_config.rollout_l2_levels,
    )
    condition_l2 = observed_l2[:context_messages]
    reference_l2 = observed_l2[
        context_messages : context_messages
        + rollout_config.num_messages_per_rollout
    ]
    message_input = message_codec.encode_processed_messages(
        condition_raw,
        vocab.ENCODING,
        train_config.token,
    ).reshape(-1)
    snapshot_book_index, initial_resting_orders = (
        _load_boundary_resting_orders(
            selected,
            context_messages=context_messages,
            snapshots=snapshots,
        )
    )
    start_state, initial_l2 = initialize_start_state(
        message_context=jnp.asarray(message_input),
        book_context=jnp.asarray(condition_model_book),
        raw_message_context=jnp.asarray(condition_raw),
        resting_orders=initial_resting_orders,
        simulator_capacity=args.simulator_capacity,
        rollout_l2_levels=rollout_config.rollout_l2_levels,
        expected_initial_l2=condition_l2[-1],
        baseline_init=rollout_config.baseline_init,
        snapshot_book_index=snapshot_book_index,
        encoder=vocab.ENCODING,
        token_config=train_config.token,
    )
    return (start_state, initial_l2, condition_raw, condition_l2,
            reference_raw, reference_l2)


def run_rollout_command(
    args: argparse.Namespace,
    *,
    command: str,
) -> RolloutCommandResult:
    validate_args(args)
    rollout_config = args.rollout_config

    # Heavy imports stay local so parser and window-selection tests do not require JAX.
    from relobgen.training.init_train import load_train_config_from_checkpoint

    train_config = load_train_config_from_checkpoint(
        str(rollout_config.checkpoint_directory),
        step=rollout_config.checkpoint_step,
    )
    context_messages = train_config.model.context_messages
    if train_config.data.book_representation != RAW_L2:
        raise NotImplementedError(
            "rollout simulator initialization currently supports raw_l2; "
            f"got {train_config.data.book_representation!r}"
        )
    sources = _window_sources(
        train_config.data.dir_name,
        date_from=args.date_from,
        date_to=args.date_to,
        total_rows=context_messages + rollout_config.num_messages_per_rollout,
        context_messages=context_messages,
        market_start_s=train_config.data.market_start_s,
        market_end_s=train_config.data.market_end_s,
    )
    if not sources:
        raise SystemExit(
            "no matching message/book artifacts in configured date range "
            f"{args.date_from}..{args.date_to}"
        )
    if rollout_config.rollout_l2_levels > RAW_L2_LEVELS:
        raise ValueError(
            "rollout_l2_levels cannot exceed the stored raw-L2 depth "
            f"{RAW_L2_LEVELS}"
        )
    run_root = args.output_directory

    import jax
    import jax.numpy as jnp
    from relobgen.evaluation import ReferenceTrajectory
    from relobgen.inference.rollout import run_rollouts
    from relobgen.inference.rollout.artifact import (
        assert_collection_compatible, rollout_window_id, save_rollout_artifact,
    )

    preparation = _prepare_method_configuration(args, train_config)
    rollout_config = args.rollout_config
    alphatrade_commit = preparation["alphatrade_commit"]
    model_book_levels = preparation["model_book_levels"]
    common_metadata = _common_metadata(
        args,
        command,
        train_config,
        alphatrade_commit=alphatrade_commit,
    )
    existing_headers = assert_collection_compatible(
        run_root,
        metadata=common_metadata,
    )
    complete_by_date: dict[str, int] = {}
    used_starts_by_date: dict[str, set[int]] = {}
    for header in existing_headers:
        artifact_date, start_idx = rollout_window_id(header.metadata)
        used_starts_by_date.setdefault(artifact_date, set()).add(start_idx)
        if header.status == "complete":
            complete_by_date[artifact_date] = (
                complete_by_date.get(artifact_date, 0) + 1
            )

    pickers: dict[str, _DateWindowPicker] = {}
    selected_next: dict[str, SelectedWindow] = {}
    for source in sources:
        picker = _DateWindowPicker(
            source,
            seed=rollout_config.window_seed,
        )
        picker.used.update(used_starts_by_date.get(source.date, ()))
        pickers[source.date] = picker
        if complete_by_date.get(source.date, 0) < rollout_config.num_windows_per_date:
            try:
                selected_next[source.date] = picker.next()
            except StopIteration as exc:
                raise SystemExit(
                    f"configured date {source.date} has no unused rollout windows "
                    "remaining before its complete-window target is met"
                ) from exc

    if not selected_next:
        return RolloutCommandResult(
            decision="COMPLETE",
            output=run_root,
            artifact_paths=[],
            attempted=0,
            accepted=0,
            rejected=0,
        )

    first_selected = next(iter(selected_next.values()))
    _first_raw, first_book = _load_window(first_selected)
    first_condition_book = prepare_model_book(
        first_book[:context_messages],
        book_grid_levels=model_book_levels,
        tick_size=train_config.data.tick_size,
    )

    attempt_one_step, encode_accepted, reference_selector_factory = _restore_rollout_model(
        args, train_config, first_condition_book, preparation,
    )

    def run_one_window(
        selected: SelectedWindow,
        snapshots: RestingOrderSnapshots,
    ):
        (start_state, initial_l2, condition_raw, condition_l2,
         reference_raw, reference_l2) = _initialize_window(
            args, train_config, selected, snapshots, model_book_levels,
        )
        result = run_rollouts(
            start_state,
            rollout_config.num_messages_per_rollout,
            _window_rng(jax, rollout_config.generation_seed, selected),
            attempt_one_step=attempt_one_step,
            encode_accepted=encode_accepted,
            num_rollouts=rollout_config.num_rollouts_per_window,
            max_candidate_attempts_per_message=args.max_candidate_attempts_per_message,
            max_incomplete_rollouts=args.max_incomplete_rollouts_per_window,
            rollout_l2_levels=rollout_config.rollout_l2_levels,
            tick_size=train_config.data.tick_size,
            on_progress=_ProgressWriter(
                progress_every=args.progress_every,
                artifact_date=selected.date,
                start_idx=selected.start_idx,
            ),
            measure_timing=args.profile,
            reference_selector_factory=reference_selector_factory,
        )
        reference = ReferenceTrajectory(
            raw_messages=jnp.asarray(reference_raw),
            l2_book_states=jnp.asarray(reference_l2),
            initial_l2_book_state=jnp.asarray(initial_l2),
            conditioning_raw_messages=jnp.asarray(condition_raw),
            conditioning_l2_book_states=jnp.asarray(condition_l2),
        )
        return result, reference

    artifact_paths: list[Path] = []
    total_attempted = 0
    total_accepted = 0
    total_rejected = 0
    for source in sources:
        snapshots = RestingOrderSnapshots(
            _paired_resting_order_file(source.message_file)
        )
        while complete_by_date.get(source.date, 0) < rollout_config.num_windows_per_date:
            selected = selected_next.pop(source.date, None)
            if selected is None:
                try:
                    selected = pickers[source.date].next()
                except StopIteration as exc:
                    raise SystemExit(
                        f"configured date {source.date} exhausted unused rollout "
                        "windows before its complete-window target was met"
                    ) from exc
            window_result, reference = run_one_window(selected, snapshots)
            artifact_path = run_root / selected.date / f"{selected.start_idx:08d}"
            save_rollout_artifact(
                window_result,
                artifact_path,
                metadata={
                    **common_metadata,
                    "selected_window": selected._asdict(),
                    "profile_timings": (
                        window_result.timing.to_dict()
                        if window_result.timing is not None
                        else {}
                    ),
                },
                reference=reference,
            )
            artifact_paths.append(artifact_path)
            total_attempted += window_result.stats.attempted
            total_accepted += window_result.stats.accepted
            total_rejected += window_result.stats.rejected
            if window_result.status == "complete":
                complete_by_date[source.date] = (
                    complete_by_date.get(source.date, 0) + 1
                )

    return RolloutCommandResult(
        decision="COMPLETE",
        output=run_root,
        artifact_paths=artifact_paths,
        attempted=total_attempted,
        accepted=total_accepted,
        rejected=total_rejected,
    )


def validate_args(args: argparse.Namespace) -> None:
    args.rollout_config.validate()
    try:
        _inclusive_dates(args.date_from, args.date_to)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.simulator_capacity <= 0:
        raise SystemExit(
            f"--simulator-capacity must be positive, got {args.simulator_capacity}"
        )
    if args.max_candidate_attempts_per_message <= 0:
        raise SystemExit(
            "--max-candidate-attempts-per-message must be positive, got "
            f"{args.max_candidate_attempts_per_message}"
        )
    if args.max_incomplete_rollouts_per_window < 0:
        raise SystemExit(
            "--max-incomplete-rollouts-per-window must be non-negative, got "
            f"{args.max_incomplete_rollouts_per_window}"
        )
    if args.progress_every <= 0:
        raise SystemExit(f"--progress-every must be positive, got {args.progress_every}")


def run_command(args: argparse.Namespace, *, command: str) -> int:
    result = run_rollout_command(args, command=command)
    if result.artifact_paths:
        print(f"Rollout run: {result.output}")
    for artifact in result.artifact_paths:
        print(f"Artifact: {artifact}")
    print(
        "Execution diagnostics: "
        f"attempted={result.attempted}, accepted={result.accepted}, "
        f"rejected={result.rejected}"
    )
    print(f"Decision: {result.decision}")
    return 0 if result.decision == "COMPLETE" else 2


def _common_metadata(
    args: argparse.Namespace,
    command: str,
    train_config: TrainConfig,
    *,
    alphatrade_commit: str,
) -> dict[str, object]:
    return {
        "command": command,
        "checkpoint_directory": args.rollout_config.checkpoint_directory,
        "checkpoint_step": args.rollout_config.checkpoint_step,
        "rollout_config": args.rollout_config.to_dict(),
        "date_from": args.date_from,
        "date_to": args.date_to,
        "training_config": train_config.to_dict(),
        "alphatrade_commit": alphatrade_commit,
        "simulator_capacity": args.simulator_capacity,
        "max_candidate_attempts_per_message": (
            args.max_candidate_attempts_per_message
        ),
        "max_incomplete_rollouts_per_window": (
            args.max_incomplete_rollouts_per_window
        ),
        "data_directory": train_config.data.dir_name,
        "context_messages": train_config.model.context_messages,
    }


def _window_rng(jax, generation_seed: int, selected: SelectedWindow):
    key = jax.random.PRNGKey(generation_seed)
    key = jax.random.fold_in(key, date.fromisoformat(selected.date).toordinal())
    return jax.random.fold_in(key, selected.start_idx)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_command(args, command=_shell_command(argv))


def _message_book_pairs(data_root: Path) -> list[tuple[Path, Path, str]]:
    message_files = sorted(data_root.glob("*_message_proc.npy"))
    book_files = sorted(data_root.glob("*_orderbook_10_proc.npy"))
    if not message_files:
        raise SystemExit(f"no processed message files found in {data_root}")
    if not book_files:
        raise SystemExit(f"no processed orderbook files found in {data_root}")
    by_stem = {
        path.name.replace("_orderbook_10_proc.npy", ""): path
        for path in book_files
    }
    pairs = []
    for message in message_files:
        stem = message.name.replace("_message_proc.npy", "")
        try:
            book = by_stem[stem]
        except KeyError as exc:
            raise SystemExit(
                f"no matching orderbook file for message file: {message}"
            ) from exc
        pairs.append((message, book, _date_from_stem(message)))
    return pairs


def _paired_resting_order_file(message_file: Path) -> Path:
    suffix = "_message_proc.npy"
    if not message_file.name.endswith(suffix):
        raise ValueError(
            f"cannot derive resting-order snapshot from message file: {message_file}"
        )
    return message_file.with_name(
        message_file.name[: -len(suffix)] + "_resting_orders.npz"
    )


def _paired_row_count(message_file: Path, book_file: Path) -> int:
    messages = np.load(message_file, mmap_mode="r", allow_pickle=True)
    book = np.load(book_file, mmap_mode="r", allow_pickle=True)
    return int(min(messages.shape[0], book.shape[0]))


def _candidate_window_starts(
    message_file: Path,
    *,
    row_count: int,
    total_rows: int,
    market_start_s: int | None,
    market_end_s: int | None,
) -> _WindowStartCandidates:
    max_start = row_count - total_rows
    if market_start_s is None:
        return _WindowStartCandidates(1, max_start, None)

    messages = np.load(message_file, mmap_mode="r", allow_pickle=True)
    if messages.ndim != 2 or messages.shape[1] <= 8:
        raise ValueError(
            "market-window filtering requires processed message arrays "
            "with time_s in column 8"
        )
    time_s = messages[:row_count, 8]
    lower = max(1, int(np.searchsorted(time_s, market_start_s, side="left")))
    upper = int(np.searchsorted(time_s, market_end_s, side="left")) - total_rows
    upper = min(upper, max_start)
    if lower > max_start or upper < lower:
        return _WindowStartCandidates(0, -1, None)
    return _WindowStartCandidates(lower, upper, None)


def _stored_snapshot_window_starts(
    starts: _WindowStartCandidates,
    *,
    context_messages: int,
    snapshot_stride: int,
    snapshot_count: int,
) -> _WindowStartCandidates:
    if starts.count <= 0 or snapshot_count <= 0:
        return _WindowStartCandidates(0, -1, np.empty(0, dtype=np.int64))
    latest_boundary = (snapshot_count - 1) * snapshot_stride
    upper = min(starts.upper, latest_boundary - context_messages + 1)
    lower = starts.lower
    if upper < lower:
        return _WindowStartCandidates(0, -1, np.empty(0, dtype=np.int64))
    first = lower + (-(lower + context_messages - 1)) % snapshot_stride
    explicit = np.arange(first, upper + 1, snapshot_stride, dtype=np.int64)
    if starts.explicit is not None:
        explicit = explicit[np.isin(explicit, starts.explicit)]
    return _WindowStartCandidates(0, -1, explicit)


def _date_from_stem(message_file: Path) -> str:
    match = re.search(r"(\d{8})", message_file.name)
    if match is None:
        raise ValueError(f"could not parse YYYYMMDD from message file: {message_file}")
    raw = match.group(1)
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"


def _load_window(selected: SelectedWindow) -> tuple[np.ndarray, np.ndarray]:
    messages = np.load(selected.message_file, mmap_mode="r", allow_pickle=True)
    book = np.load(selected.book_file, mmap_mode="r", allow_pickle=True)
    return (
        np.asarray(messages[selected.start_idx : selected.end_idx]),
        np.asarray(book[selected.start_idx : selected.end_idx]),
    )


def _load_boundary_resting_orders(
    selected: SelectedWindow,
    *,
    context_messages: int,
    snapshots: RestingOrderSnapshots,
) -> tuple[int, np.ndarray]:
    boundary_idx = selected.start_idx + context_messages - 1
    return boundary_idx, np.asarray(snapshots[boundary_idx])


def _observed_l2_states(stored_books: np.ndarray, *, levels: int) -> np.ndarray:
    if levels <= 0 or levels > RAW_L2_LEVELS:
        raise ValueError(
            f"levels must be between 1 and {RAW_L2_LEVELS}, got {levels}"
        )
    books = np.asarray(stored_books)
    expected_width = 1 + RAW_L2_LEVELS * 4
    if books.ndim != 2 or books.shape[1] != expected_width:
        raise ValueError(
            f"stored raw-L2 books must have shape (N, {expected_width})"
        )
    return books[:, 1 : 1 + levels * 4].astype(np.int32, copy=False)


def _require_matching_boundary_l2(
    simulator_l2: np.ndarray,
    observed_l2: np.ndarray,
    *,
    snapshot_book_index: int,
) -> None:
    if not np.array_equal(np.asarray(simulator_l2), np.asarray(observed_l2)):
        raise ValueError(
            "resting-order boundary L2 does not match the final conditioning "
            f"book row at index {snapshot_book_index}"
        )


def _verify_git_commit(root: Path, expected_commit: str, label: str) -> str:
    completed = subprocess.run(
        ["git", f"--git-dir={root / '.git'}", f"--work-tree={root}", "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    )
    commit = completed.stdout.strip()
    if expected_commit and commit != expected_commit:
        raise SystemExit(
            f"{label} commit mismatch: expected {expected_commit}, observed {commit}"
        )
    return commit


def _shell_command(argv: Sequence[str] | None = None) -> str:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    parts = [sys.executable, "-m", "relobgen.cli.run_rollout", *cli_args]
    return " ".join(shlex.quote(str(part)) for part in parts)


if __name__ == "__main__":
    raise SystemExit(main())
