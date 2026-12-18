# ReLOBGen: Replayable Limit Order Book Message Generation

<p align="center">Official code for ReLOBGen</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.35867"><img src="https://img.shields.io/badge/arXiv-2609.35867-b31b1b.svg" alt="arXiv"></a>
  <a href="https://junoh-kang.github.io/projects/relobgen"><img src="https://img.shields.io/badge/Project-Page-1f6feb.svg" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-147d92.svg" alt="License: MIT"></a>
</p>

Junoh Kang<sup>1</sup> · Kiseop Lee<sup>2</sup> · Bohyung Han<sup>1,3</sup>

<sup>1</sup> ECE · <sup>3</sup> IPAI, Seoul National University · <sup>2</sup> Department of Statistics, Purdue University

> **📢 News**
>
> ReLOBGen has been accepted at **ICLR**!

<p align="center">
  <a href="https://junoh-kang.github.io/projects/relobgen/">
    <img src="assets/highlights.svg" width="100%" alt="100% replayability in 500-message rollouts on GOOG and INTC without correction or rejection. Compared with LOBS5, ReLOBGen is 2.7–3.6× faster per replayed message and achieves 37–50% lower distance to real distributions on LOB-Bench.">
  </a>
</p>

**Replayable by construction.** ReLOBGen generates messages that a simulator can apply directly to the current limit order book.

<p align="center">
  <img src="assets/reference-first.svg" width="100%" alt="Generate the event type and side (Eₙ), select an eligible resting order (Rₙ), then generate the remaining fields (Xₙ) with invalid values masked.">
</p>

[Installation](#installation) · [Data and storage](#data-and-storage) · [Training](#training) · [Rollout and evaluation](#rollout-and-evaluation) · [MarketGPT 100M](configs/marketgpt/README.md)

## Installation

Clone the repository with its pinned dependencies. AlphaTrade handles order book replay, LOB-Bench evaluates rollouts, and the upstream MarketGPT model provides a reference for equivalence tests.

```bash
git clone --recursive https://github.com/Junoh-Kang/relobgen.git
cd relobgen
```

For an existing clone, run `git submodule update --init --recursive`. Run the remaining commands from the repository root.

| Backbone | Framework | Start here |
| --- | --- | --- |
| S5, 6.3M or 35M | JAX | [Training](#training) |
| MarketGPT, 100M | JAX | [GOOG and JPM guide](configs/marketgpt/README.md) |

Use the same Python 3.10 and CUDA 12 environment for both backbones. JAX and Flax handle training and inference. The CPU build of PyTorch provides the data loader and runs optional upstream comparison tests. Model weights are not distributed.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/docker-cu12.txt \
    --find-links https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
python -m pip install -e .
```

Check the installation without market data or checkpoints.

```bash
python -m relobgen.cli.train --help
python -m relobgen.cli.run_rollout --help
```

## Data and storage

Supply your own market data. The repository contains code and configuration files. Training creates the checkpoints used in the examples below.

```bash
mkdir -p _datasets _checkpoints _outputs
```

| Directory | Contents |
| --- | --- |
| `_datasets/` | Raw market data, processed messages, order books and resting-order snapshots |
| `_checkpoints/` | Backbone and selection-head checkpoints, token caches and training logs |
| `_outputs/` | Rollout artifacts, evaluation results and run summaries |

These are local directories ignored by Git. The leading underscore is part of the paths used in the example configs. For external storage, create symbolic links with the same names to existing directories **instead of** running `mkdir`. Each directory can live on a different disk.

### Prepare GOOG data

If you already have matching LOBSTER-style message and order book CSVs, place them in `_datasets/LOBSTER/GOOG/` and skip the conversion step. For Databento MBO, put one instrument’s `*.mbo.csv` files in `_datasets/DATABENTO/GOOG/` and run the converter.

```bash
python -m relobgen.cli.databento_to_lobster \
    --input _datasets/DATABENTO/GOOG --output _datasets/LOBSTER/GOOG
```

Preprocess the paired CSVs with `live_order` to create message and book arrays plus the `*_resting_orders.npz` snapshots needed for selection and replay.

```bash
python -m relobgen.cli.preprocess \
    --input _datasets/LOBSTER/GOOG --output _datasets/LOBS5_LIVE_ORDER/GOOG \
    --message-preprocessing live_order
```

## Training

### S5

The [35M full-year preset](configs/model_35m_full.yaml) uses 248 training days, 10 validation days and eight devices. Check the dates, `data.dir_name` and `runtime.num_devices` before training. The [6.3M](configs/model_6_3m.yaml) and [35M](configs/model_35m.yaml) shorter presets use 38 training days and five validation days. W&B logging is off by default.

```bash
python -m relobgen.cli.train --config configs/model_35m_full.yaml
```

For the LOBS5 baseline, copy the config, set `token.factorization` to `reference_last` and choose separate checkpoint and W&B directories.

### MarketGPT

The [100M guide](configs/marketgpt/README.md) uses the same training and rollout commands with separate GOOG and JPM configs. The model consumes 22 tokens per message and predicts the next token at every position. A frozen reference-first backbone supports baseline, uniform and learned selection.

### Reference-selection head

For a reference-first JAX backbone, set `backbone.checkpoint_directory` and `backbone.checkpoint_step` in [ref_head.yaml](configs/ref_head.yaml) to the checkpoint you want to freeze. The supplied config uses the final full-year S5 checkpoint at 433,305,600 training samples.

```bash
python -m relobgen.cli.train_reference_head --config configs/ref_head.yaml
```

## Rollout and evaluation

The [rollout preset](configs/rollout.yaml) uses the full-year S5 backbone and the trained selection head. If you changed either training config, update the checkpoint directories and steps before generating rollouts. The preset runs 100 windows per day with 100 messages per window. Set `num_messages_per_rollout` to `500` for the horizon reported above.

| `reference_selection` | `field_masking` | `selection_head_checkpoint_*` |
| --- | --- | --- |
| `selection_head` | `true` | Set directory and step |
| `uniform` | `true` | Omit both keys |
| `baseline` | Omit | Omit both keys |

```bash
python -m relobgen.cli.run_rollout --config configs/rollout.yaml \
    --output-directory _outputs/rollouts/relobgen_goog \
    --date-from 2026-01-16 --date-to 2026-01-30
```

LOB-Bench uses a separate Python 3.11 environment because it requires different JAX and NumPy versions. Keep the main environment active. The evaluation command uses `.venv-lobbench` and writes results under the rollout directory.

```bash
python3.11 -m venv .venv-lobbench
.venv-lobbench/bin/python -m pip install -r requirements/lob-bench-fast.txt
python -m relobgen.cli.eval_rollout _outputs/rollouts/relobgen_goog --eval all
```

To measure teacher-forced NLL directly on held-out data, run the following command with the backbone checkpoint.

```bash
python -m relobgen.cli.eval_nll \
    --checkpoint-root _checkpoints/model_35m_full/ref-first/checkpoints --checkpoint-step 433305600 \
    --data-root _datasets/LOBS5_LIVE_ORDER/GOOG \
    --holdout-date-from 2026-01-16 --holdout-date-to 2026-01-30 --holdout-days 10 \
    --output-root _outputs/nll/model_35m_full
```

## Citation

Please cite the paper if you use ReLOBGen in your research.

```bibtex
@article{kang2026relobgen,
  title   = {ReLOBGen: Replayable Limit Order Book Message Generation},
  author  = {Kang, Junoh and Lee, Kiseop and Han, Bohyung},
  journal = {arXiv preprint arXiv:2609.35867},
  year    = {2026},
}
```

## Acknowledgements and license

ReLOBGen builds on [LOBS5](https://github.com/peernagy/LOBS5), [S5](https://github.com/lindermanlab/S5) and [MarketGPT](https://github.com/aaron-wheeler/MarketGPT). Our forks of [AlphaTrade](https://github.com/Junoh-Kang/AlphaTrade) and [LOB-Bench](https://github.com/Junoh-Kang/lob_bench) support order book replay and evaluation.

ReLOBGen is distributed under the [MIT License](LICENSE). See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream credits, pinned revisions and license exceptions.
