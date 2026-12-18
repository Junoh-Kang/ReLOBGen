"""Evaluate teacher-forced NLL and reference-first semantic validity mass."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import sys
from typing import Sequence


DEFAULT_DATA_ROOT = Path("_datasets/LOBS5_LIVE_ORDER/GOOG")


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Persist target-level teacher-forced NLL and, for reference_first, "
            "message-level semantic-invalid mass."
        ),
    )
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--holdout-date-from", default="2025-03-10")
    parser.add_argument("--holdout-date-to", default="2025-03-14")
    parser.add_argument("--holdout-days", type=int, default=5)
    parser.add_argument("--num-messages", type=int, default=1_024)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def run_command(args: argparse.Namespace, *, command: str) -> int:
    del command

    import jax
    from flax import jax_utils

    from relobgen.data.lobster_dataset import LOBSTER_Dataset
    from relobgen.data.processed_messages import resolve_dataset_provenance
    from relobgen.data.selection import (
        build_target_subset_manifest,
        select_date_splits,
    )
    from relobgen.evaluation.teacher_forced import (
        evaluate_validation_targets,
        save_target_loss_artifact,
        summarize_target_losses,
    )
    from relobgen.training.init_train import (
        init_train_state,
        load_checkpoint,
        load_train_config_from_checkpoint,
        runtime_args_from_train_config,
    )
    from relobgen.configs.training import MARKETGPT
    from relobgen.training.train_helpers import eval_step, prep_batch

    train_config = load_train_config_from_checkpoint(
        str(args.checkpoint_root),
        step=args.checkpoint_step,
    )
    checkpoint_args = runtime_args_from_train_config(train_config)
    is_marketgpt = train_config.model.architecture == MARKETGPT

    message_files = sorted(args.data_root.glob("*message*.npy"))
    # MarketGPT is message-only; S5 keeps loading book files as before.
    book_files = (
        None
        if is_marketgpt
        else sorted(args.data_root.glob("*_orderbook_10_proc.npy"))
    )
    splits = select_date_splits(
        message_files,
        book_files,
        train_date_from=train_config.data.train_date_from,
        train_date_to=train_config.data.train_date_to,
        train_days=train_config.data.train_days,
        val_date_from=args.holdout_date_from,
        val_date_to=args.holdout_date_to,
        val_days=args.holdout_days,
    )
    holdout = LOBSTER_Dataset(
        splits.val.message_paths,
        n_messages=checkpoint_args.msg_seq_len,
        mask_fn=LOBSTER_Dataset.causal_mask,
        seed=args.subset_seed,
        n_cache_files=0,
        randomize_offset=False,
        book_files=None if is_marketgpt else splits.val.book_paths,
        use_simple_book=checkpoint_args.use_simple_book,
        book_transform=checkpoint_args.book_transform,
        book_representation=checkpoint_args.book_representation,
        book_depth=checkpoint_args.book_depth,
        stored_book_width=getattr(checkpoint_args, "stored_book_width", None),
        market_start_s=checkpoint_args.market_start_s,
        market_end_s=checkpoint_args.market_end_s,
        max_sequences_per_file=checkpoint_args.max_sequences_per_file,
        token_config=train_config.token,
    )
    provenance = resolve_dataset_provenance(splits.val.message_paths)
    if provenance.message_preprocessing != train_config.data.message_preprocessing:
        raise ValueError(
            "dataset provenance does not match checkpoint DataConfig: "
            f"expected message_preprocessing={train_config.data.message_preprocessing!r}; "
            f"got message_preprocessing={provenance.message_preprocessing!r}"
        )
    manifest = build_target_subset_manifest(
        holdout,
        num_messages=args.num_messages,
        seed=args.subset_seed,
    )

    checkpoint_args.num_devices = jax.local_device_count()
    batch_size = args.batch_size or checkpoint_args.bsz
    if batch_size % checkpoint_args.num_devices != 0:
        raise ValueError("--batch-size must be divisible by the local device count")
    checkpoint_args.bsz = batch_size
    state, model_cls = init_train_state(
        checkpoint_args,
        n_classes=holdout.vocab.counter,
        seq_len=holdout.seq_len,
        book_dim=(
            train_config.model.book_grid_levels + 1
            if train_config.model.book_grid_levels
            else 0
        ),
        book_seq_len=holdout.L_book,
    )
    restored = load_checkpoint(
        jax_utils.unreplicate(state),
        str(args.checkpoint_root),
        train_config.to_dict(),
        step=args.checkpoint_step,
    )
    state = jax_utils.replicate(restored["model"])
    if is_marketgpt:
        from relobgen.training.marketgpt import lm_eval_step as eval_step

        model = model_cls(training=False)
    else:
        model = model_cls(training=False, step_rescale=1)

    def predict_log_probs(batch):
        inputs, labels, integration_timesteps = prep_batch(
            batch,
            holdout.seq_len,
            holdout.vocab.counter,
            checkpoint_args.num_devices,
            use_message_token_input=checkpoint_args.use_message_token_input,
            book_depth=checkpoint_args.book_depth,
            tick_size=checkpoint_args.tick_size,
        )
        _, log_probs = eval_step(
            inputs,
            labels,
            integration_timesteps,
            state,
            model.apply,
            checkpoint_args.batchnorm,
        )
        return log_probs

    losses = evaluate_validation_targets(
        dataset=holdout,
        manifest=manifest,
        batch_size=batch_size,
        predict_log_probs=predict_log_probs,
        book_grid_levels=checkpoint_args.book_depth,
        tick_size=checkpoint_args.tick_size,
    )
    summary = summarize_target_losses(
        losses,
        message_factorization=(train_config.token.factorization),
    )
    save_target_loss_artifact(
        args.output_root,
        manifest=manifest,
        losses=losses,
        summary=summary,
        provenance={
            "checkpoint_root": str(args.checkpoint_root),
            "checkpoint_step": args.checkpoint_step,
            "training_config": train_config.to_dict(),
            "data_root": str(args.data_root),
            "holdout_date_from": args.holdout_date_from,
            "holdout_date_to": args.holdout_date_to,
            "holdout_days": args.holdout_days,
            "manifest_hash": manifest["manifest_hash"],
        },
    )
    print(f"Saved teacher-forced NLL artifact to {args.output_root}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_command(args, command=_shell_command(argv))


def _shell_command(argv: Sequence[str] | None = None) -> str:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    return " ".join(
        shlex.quote(str(part))
        for part in [sys.executable, "-m", "relobgen.cli.eval_nll", *cli_args]
    )


if __name__ == "__main__":
    raise SystemExit(main())
