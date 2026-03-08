# SLURM_HOW.md

This guide covers how to run and manage Marin pretraining jobs on Yen SLURM for this repository.

## 1) Prerequisites

From project root:

```bash
source ./activate_marin_env.sh
```

This loads:
- Marin venv
- `.env.marin` tokens (for HF/W&B)

Key requirement:
- `HF_TOKEN` must be set when default validation is enabled (`PRETRAIN_USE_DEFAULT_VALIDATION=1`).

## 2) Default job shape in this repo

`slurm/submit_pretrain_matrix.sh` submits `slurm/run_pretrain_4xa40.sbatch` with defaults:

- Partition: `gpu`
- GPUs: `4` (A40)
- CPUs: `64`
- Memory: `250G`
- Time: `24:00:00`
- Job name: `marin-pretrain`
- Logs: `/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/logs/marin-pretrain-<jobid>.out|.err`

The submission wrapper also enforces Yen GPU limits:
- `SLURM_CPUS` is clamped to `64` max.
- For `gpu` partition, memory is clamped to node cap (`257370M`).

## 3) Submit jobs

Single run:

```bash
bash slurm/submit_pretrain_matrix.sh dense_150m 1
bash slurm/submit_pretrain_matrix.sh moe_150m 1
bash slurm/submit_pretrain_matrix.sh dense_300m 1
bash slurm/submit_pretrain_matrix.sh moe_300m 1
```

Submit all model/seed combinations:

```bash
bash slurm/submit_pretrain_matrix.sh all
```

## 4) Override resources or run knobs

One-off override example:

```bash
SLURM_TIME=24:00:00 \
SLURM_MEM=250G \
SLURM_CPUS=64 \
PRETRAIN_OVERRIDE_BATCH=128 \
PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM=1 \
PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM=1 \
HF_DATASETS_TRUST_REMOTE_CODE=1 \
bash slurm/submit_pretrain_matrix.sh moe_300m 1
```

Important variables:
- `SLURM_PARTITION`, `SLURM_TIME`, `SLURM_MEM`, `SLURM_CPUS`
- `PRETRAIN_OVERRIDE_BATCH`
- `PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM`
- `PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM`
- `PRETRAIN_ENABLE_IN_TRAIN_HARNESS` (default `1`)
- `PRETRAIN_ENABLE_FINAL_EVAL` (default `1`)

## 5) Monitor running jobs

List your jobs:

```bash
squeue -u "$USER" -h -o "%A %T %j %M %L %R"
```

Detailed view of one job:

```bash
scontrol show jobid -dd <jobid>
```

Tail scheduler logs:

```bash
tail -f /zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/logs/marin-pretrain-<jobid>.out
tail -f /zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/logs/marin-pretrain-<jobid>.err
```

Tail run-level Marin log:

```bash
tail -f /zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/project/logs/<run_id>.log.log
```

(`run_id` example: `moe_300m_s1-f26139`)

## 6) Resume a timed-out or interrupted run

Re-submit the same model + seed:

```bash
bash slurm/submit_pretrain_matrix.sh moe_300m 1
```

Marin resumes from latest checkpoint under the same run ID path.

Confirm resume in log:

```bash
rg -n "Discovered latest checkpoint|Loading checkpoint from|Resuming wandb run" \
  /zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/logs/marin-pretrain-<jobid>.err
```

Typical resume evidence:
- `Discovered latest checkpoint .../checkpoints/step-<N>`
- `Loading checkpoint from .../checkpoints/step-<N>`

## 7) Cancel jobs

Cancel one job:

```bash
scancel <jobid>
```

Cancel all your jobs (use carefully):

```bash
scancel -u "$USER"
```

## 8) Where artifacts are stored

Checkpoints:

```text
/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/runs/checkpoints/polite_arch_pretrain/<run_id>/checkpoints/step-*
```

Tokenized caches / dataset caches:

```text
/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/runs/tokenized/
```

Scheduler logs:

```text
/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/logs/
```

Run-level logs:

```text
/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/project/logs/
```

## 9) Common failure checks

1. `HF_TOKEN` missing:
- Symptom: early exit before train startup.
- Fix: `source ./activate_marin_env.sh` and verify token in `.env.marin`.

2. HF gated dataset access (401):
- Symptom: errors fetching `allenai/paloma`.
- Fix: ensure token has access to gated dataset and is exported in job env.

3. Remote dataset code warnings:
- Keep `HF_DATASETS_TRUST_REMOTE_CODE=1` in submissions.

4. Memory pressure:
- If OOM, reduce activation pressure using model parallel/microbatch settings (for this repo: `PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM` and eval parallelism), then re-submit.
