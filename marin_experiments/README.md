# Marin Experiment Files (Generated from `03_experiment_design_4xa40_1e20.md`)

This folder contains runnable/scaffold experiment configs for the 4xA40 campaign.

## Files

- `exp_pretrain_matrix_4xa40.py`
  - Runnable dense vs MoE pretraining matrix.
  - Builds 8 runs by default: `{dense,moe} x {150m,300m} x {seed 1,2}`.
- `exp_politeness_sft_matrix.py`
  - Runnable full-SFT matrix for politeness once checkpoints are available.
- `exp_sparse_reg_scaffold.py`
  - Sparse-regularization sweep config scaffold (not yet wired into train loss).
- `exp_steering_eval_scaffold.py`
  - Inference-time steering sweep scaffold (CAA-style parameters and reporting plan).
- `common.py`
  - Shared model/resource/budget helpers.

## Environment

Activate the project-local virtual environment:

```bash
source .venv/bin/activate
```

This `.venv` is wired to local Marin source and dependencies under `/Users/ann/marin`.

If you want `.venv` + tokens/prefix loaded in one step:

```bash
source ./activate_marin_env.sh
```

## Run Pretraining Matrix

```bash
python -m marin_experiments.exp_pretrain_matrix_4xa40 --prefix /tmp/marin_runs
```

Optional dataset override (otherwise uses Marin prebuilt FineWeb-EDU 10B cache).
Override should point to an existing pretokenized cache directory:

```bash
export MARIN_TOKENIZED_DATA="gs://your-bucket/tokenized/your-mixture"
python -m marin_experiments.exp_pretrain_matrix_4xa40 --prefix /tmp/marin_runs
```

Optional job slicing controls:

```bash
# choose model subset
export PRETRAIN_MODELS="dense_150m,moe_150m"
# choose seed subset
export PRETRAIN_SEEDS="1"
# cap total launched runs
export PRETRAIN_MAX_RUNS="1"
python -m marin_experiments.exp_pretrain_matrix_4xa40 --prefix /tmp/marin_runs
```

## Run Politeness SFT Matrix

1) Edit `CHECKPOINTS` in `exp_politeness_sft_matrix.py`.
2) Set one of:
- `POLITENESS_TOKENIZED_DATA` (already tokenized),
- or `POLITENESS_RAW_DATA_GLOB` (raw files to tokenize).

```bash
export POLITENESS_TOKENIZED_DATA="gs://your-bucket/tokenized/politeness"
python -m marin_experiments.exp_politeness_sft_matrix --prefix /tmp/marin_runs
```

## Sparse-Reg and Steering

These are explicit scaffolds:

```bash
python -m marin_experiments.exp_sparse_reg_scaffold
python -m marin_experiments.exp_steering_eval_scaffold
```

Both are designed to be completed with custom loss/inference plumbing in follow-up work.
