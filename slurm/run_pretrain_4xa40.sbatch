#!/bin/bash
#
# Submit one Marin pretraining run on 4xA40 (Yen).
# Environment variables expected (set by submit_pretrain_matrix.sh or manually):
#   PROJECT_ROOT         e.g. /zfs/projects/students/<id>/llm_sparsity_alignment/project
#   MARIN_VENV_ACTIVATE  e.g. /zfs/projects/students/<id>/llm_sparsity_alignment/marin/.venv/bin/activate
#   RUNS_DIR             e.g. /zfs/projects/students/<id>/llm_sparsity_alignment/runs
#   PRETRAIN_MODELS      one of dense_150m,moe_150m,dense_300m,moe_300m
#   PRETRAIN_SEEDS       e.g. 1 or 2
#
# Optional:
#   PRETRAIN_MAX_RUNS
#   MARIN_TOKENIZED_DATA
#   PRETRAIN_OVERRIDE_BATCH
#   PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM
#   PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM
#   HF_DATASETS_TRUST_REMOTE_CODE
#   WANDB_API_KEY / HF_TOKEN / WANDB_ENTITY
#
#SBATCH -J marin-pretrain
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 64
#SBATCH --mem=250G
#SBATCH -t 24:00:00
#SBATCH --exclude=yen-gpu1
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err

set -euo pipefail

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  echo "PROJECT_ROOT is required."
  exit 1
fi
if [[ -z "${MARIN_VENV_ACTIVATE:-}" ]]; then
  echo "MARIN_VENV_ACTIVATE is required."
  exit 1
fi
if [[ -z "${RUNS_DIR:-}" ]]; then
  echo "RUNS_DIR is required."
  exit 1
fi
if [[ -z "${PRETRAIN_MODELS:-}" ]]; then
  echo "PRETRAIN_MODELS is required."
  exit 1
fi
if [[ -z "${PRETRAIN_SEEDS:-}" ]]; then
  echo "PRETRAIN_SEEDS is required."
  exit 1
fi

source "${MARIN_VENV_ACTIVATE}"
cd "${PROJECT_ROOT}"

# Load project environment (HF/W&B/etc.) in the batch context.
if [[ -f "${PROJECT_ROOT}/.env.marin" ]]; then
  # shellcheck source=/dev/null
  source "${PROJECT_ROOT}/.env.marin"
fi

# Fail fast when default validation is enabled: setup fetches gated HF assets.
if [[ "${PRETRAIN_USE_DEFAULT_VALIDATION:-1}" != "0" ]] && [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set while PRETRAIN_USE_DEFAULT_VALIDATION is enabled."
  echo "Load it in ${PROJECT_ROOT}/.env.marin, export it before submit, or set PRETRAIN_USE_DEFAULT_VALIDATION=0."
  exit 1
fi

# Keep logs/checkpoints under shared project storage.
export MARIN_PREFIX="${RUNS_DIR}"

# Match the 4xA40 resource preset in marin_experiments/common.py.
export PRETRAIN_RESOURCE="${PRETRAIN_RESOURCE:-a40_x4}"
export PRETRAIN_MAX_RUNS="${PRETRAIN_MAX_RUNS:-1}"
export PRETRAIN_OVERRIDE_BATCH="${PRETRAIN_OVERRIDE_BATCH:-128}"
export PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM="${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM:-1}"
export PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM="${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM:-${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}}"
export HF_DATASETS_TRUST_REMOTE_CODE="${HF_DATASETS_TRUST_REMOTE_CODE:-1}"

if ! [[ "${PRETRAIN_OVERRIDE_BATCH}" =~ ^[0-9]+$ ]] || [[ "${PRETRAIN_OVERRIDE_BATCH}" -lt 1 ]]; then
  echo "PRETRAIN_OVERRIDE_BATCH must be a positive integer; got '${PRETRAIN_OVERRIDE_BATCH}'."
  exit 1
fi
if ! [[ "${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}" =~ ^[0-9]+$ ]] || [[ "${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}" -lt 1 ]]; then
  echo "PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM must be a positive integer; got '${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}'."
  exit 1
fi
if ! [[ "${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM}" =~ ^[0-9]+$ ]] || [[ "${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM}" -lt 1 ]]; then
  echo "PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM must be a positive integer; got '${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM}'."
  exit 1
fi
if [[ "${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}" -gt "${PRETRAIN_OVERRIDE_BATCH}" ]]; then
  echo "PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM (${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}) cannot exceed PRETRAIN_OVERRIDE_BATCH (${PRETRAIN_OVERRIDE_BATCH})."
  exit 1
fi
if [[ "${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM}" -gt "${PRETRAIN_OVERRIDE_BATCH}" ]]; then
  echo "PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM (${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM}) cannot exceed PRETRAIN_OVERRIDE_BATCH (${PRETRAIN_OVERRIDE_BATCH})."
  exit 1
fi

# Reasonable defaults for long pretraining runs on cluster.
export PRETRAIN_ENABLE_IN_TRAIN_HARNESS="${PRETRAIN_ENABLE_IN_TRAIN_HARNESS:-1}"
export PRETRAIN_ENABLE_FINAL_EVAL="${PRETRAIN_ENABLE_FINAL_EVAL:-1}"

echo "=== Slurm job info ==="
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node list: ${SLURM_JOB_NODELIST:-unknown}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-unset}"
echo "SLURM_MEM_PER_NODE: ${SLURM_MEM_PER_NODE:-unset}"
echo "SLURM_MEM_PER_CPU: ${SLURM_MEM_PER_CPU:-unset}"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "MARIN_PREFIX=${MARIN_PREFIX}"
echo "PRETRAIN_MODELS=${PRETRAIN_MODELS}"
echo "PRETRAIN_SEEDS=${PRETRAIN_SEEDS}"
echo "PRETRAIN_MAX_RUNS=${PRETRAIN_MAX_RUNS}"
echo "PRETRAIN_OVERRIDE_BATCH=${PRETRAIN_OVERRIDE_BATCH}"
echo "PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM=${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM}"
echo "PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM=${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM}"
echo "HF_DATASETS_TRUST_REMOTE_CODE=${HF_DATASETS_TRUST_REMOTE_CODE}"
echo "PRETRAIN_RESOURCE=${PRETRAIN_RESOURCE}"
echo "======================"

python - <<'PY'
import jax
print("jax devices:", jax.devices())
print("num_devices:", len(jax.devices()))
PY

python -m marin_experiments.exp_pretrain_matrix_4xa40 --prefix "${MARIN_PREFIX}"
