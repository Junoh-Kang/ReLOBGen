# MarketGPT 100M with ReLOBGen

Use the [S5 installation](../../README.md#installation) and run these commands from the repository root. Both backbones use JAX, Flax and the same CPU data loader. Train your own weights before inference. The JAX commands read Orbax checkpoints.

## Data

Follow the [data preparation guide](../../README.md#data-and-storage) for each stock. Use ten-level order books and live-order preprocessing. Keep each ticker's message arrays, book arrays and resting-order snapshots together under `_datasets/LOBS5_LIVE_ORDER/<TICKER>/`.

| Ticker | Training (20 days) | Validation (5 days) | Rollout (5 days) |
| --- | --- | --- | --- |
| GOOG | Jan 2 – Feb 3 | Feb 4–10 | Feb 11–18 |
| JPM | Jan 2–31 | Feb 3–7 | Feb 10–14 |

All dates are in 2025. The loader checks the number of trading days in each training and validation range. The selector needs 1,024 eligible validation boundaries. For JPM, preprocess the five validation days with `--resting-order-stride 10` using a directory containing only those CSV pairs. Keep the default stride of 500 for training and rollout dates. If you already processed the validation dates, use a fresh output directory or explicitly request `--overwrite` for those dates.

## Train the backbone and selector

The 100M preset has 94,178,304 trainable parameters, 12 layers, 12 heads and width 768. Each sequence contains 500 messages (11,000 tokens). The trainer accumulates gradients one sequence at a time on each device, then averages across devices before one AdamW update. The global batch of 40 sequences gives 8,000 updates for 320,000 training samples.

Choose a stock once for all commands below.

```bash
stock=goog  # or jpm
case "$stock" in
  goog) suffix=""; start=2025-02-11; end=2025-02-18 ;;
  jpm)  suffix="_jpm"; start=2025-02-10; end=2025-02-14 ;;
esac
cfg=configs/marketgpt
```

The backbone defaults to two devices. For a single GPU, use `CUDA_VISIBLE_DEVICES=0` and add `--runtime-num-devices 1` to the first command. The second command freezes the trained backbone and fits the reference-selection head.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m relobgen.cli.train \
    --config "$cfg/ref_first_100m${suffix}.yaml"

CUDA_VISIBLE_DEVICES=0 python -m relobgen.cli.train_reference_head \
    --config "$cfg/selection_head${suffix}.yaml"
```

Checkpoints are stored under `_checkpoints/marketgpt_100m_jax/<stock>/`. The backbone step counts sequences. The selector step counts anchor samples, with fixed budgets of 12,670,208 for GOOG and 698,880 for JPM. The supplied configs use the final checkpoints. If you change a budget, update the corresponding checkpoint steps in the downstream configs.

## Generate rollouts

```bash
CUDA_VISIBLE_DEVICES=0 python -m relobgen.cli.run_rollout \
    --config "$cfg/rollout${suffix}.yaml" \
    --output-directory "_outputs/rollouts/marketgpt_100m_${stock}" \
    --date-from "$start" --date-to "$end"
```

The presets generate 500 messages for each of 100 starting windows per day. The decoder prefills its KV cache from the current context and reuses it within each message. For a smaller run, reduce `num_windows_per_date` and `num_messages_per_rollout` in a copy of the rollout config. To run without a trained selection head, follow the [baseline or uniform settings](../../README.md#rollout-and-evaluation) and use a separate output directory.
