#!/usr/bin/env bash
# Submit Marin pretraining runs to Yen Slurm.
#
# Usage:
#   bash slurm/submit_pretrain_matrix.sh all
#   bash slurm/submit_pretrain_matrix.sh dense_150m 1
#
# Optional env overrides:
#   LLM_ROOT=/zfs/projects/students/<id>/llm_sparsity_alignment
#   PROJECT_ROOT=$LLM_ROOT/project
#   MARIN_VENV_ACTIVATE=$LLM_ROOT/marin/.venv/bin/activate
#   RUNS_DIR=$LLM_ROOT/runs
#   LOG_DIR=$LLM_ROOT/logs
#   SLURM_PARTITION=gpu
#   SLURM_TIME=24:00:00
#   SLURM_MEM=250G
#   SLURM_CPUS=64
#   PRETRAIN_OVERRIDE_BATCH=128
#   PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM=1
#   PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM=1
#   HF_DATASETS_TRUST_REMOTE_CODE=1
#   PRETRAIN_ENABLE_IN_TRAIN_HARNESS=1
#   PRETRAIN_ENABLE_FINAL_EVAL=1
#   PRETRAIN_MAX_RUNS=1

set -euo pipefail

MODE="${1:-all}"
SEED="${2:-}"

LLM_ROOT="${LLM_ROOT:-/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment}"
PROJECT_ROOT="${PROJECT_ROOT:-${LLM_ROOT}/project}"
MARIN_VENV_ACTIVATE="${MARIN_VENV_ACTIVATE:-${LLM_ROOT}/marin/.venv/bin/activate}"
RUNS_DIR="${RUNS_DIR:-${LLM_ROOT}/runs}"
LOG_DIR="${LOG_DIR:-${LLM_ROOT}/logs}"

# Load project env so tokens are present in --export=ALL job env.
if [[ -f "${PROJECT_ROOT}/.env.marin" ]]; then
  # shellcheck source=/dev/null
  source "${PROJECT_ROOT}/.env.marin"
fi

if [[ "${PRETRAIN_USE_DEFAULT_VALIDATION:-1}" != "0" ]] && [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set while PRETRAIN_USE_DEFAULT_VALIDATION is enabled."
  echo "Run: source ${PROJECT_ROOT}/activate_marin_env.sh"
  echo "Or export HF_TOKEN manually, or set PRETRAIN_USE_DEFAULT_VALIDATION=0."
  exit 1
fi

SLURM_PARTITION="${SLURM_PARTITION:-gpu}"
SLURM_TIME="${SLURM_TIME:-24:00:00}"
SLURM_MEM="${SLURM_MEM:-250G}"
SLURM_CPUS="${SLURM_CPUS:-64}"
MAX_GPU_NODE_MEM_MIB=257370

if ! [[ "${SLURM_CPUS}" =~ ^[0-9]+$ ]] || [[ "${SLURM_CPUS}" -lt 1 ]]; then
  echo "SLURM_CPUS must be a positive integer; got '${SLURM_CPUS}'."
  exit 1
fi
if [[ "${SLURM_CPUS}" -gt 64 ]]; then
  echo "SLURM_CPUS=${SLURM_CPUS} exceeds GPU queue limit; clamping to 64."
  SLURM_CPUS=64
fi

if [[ "${SLURM_PARTITION}" == "gpu" ]]; then
  if [[ "${SLURM_MEM}" =~ ^([0-9]+)[Mm]$ ]]; then
    REQUESTED_MEM_MIB="${BASH_REMATCH[1]}"
  elif [[ "${SLURM_MEM}" =~ ^([0-9]+)[Gg]$ ]]; then
    REQUESTED_MEM_MIB="$(( BASH_REMATCH[1] * 1024 ))"
  else
    echo "For gpu jobs, SLURM_MEM must use M or G units (example: 257000M or 251G)."
    echo "Got: '${SLURM_MEM}'"
    exit 1
  fi

  if [[ "${REQUESTED_MEM_MIB}" -gt "${MAX_GPU_NODE_MEM_MIB}" ]]; then
    echo "SLURM_MEM=${SLURM_MEM} exceeds gpu node cap (${MAX_GPU_NODE_MEM_MIB}M); clamping."
    SLURM_MEM="${MAX_GPU_NODE_MEM_MIB}M"
  fi
fi

SBATCH_SCRIPT="${PROJECT_ROOT}/slurm/run_pretrain_4xa40.sbatch"

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  echo "Missing sbatch script: ${SBATCH_SCRIPT}"
  echo "Copy this repository to Yen first."
  exit 1
fi

mkdir -p "${RUNS_DIR}" "${LOG_DIR}"

submit_one() {
  local model="$1"
  local seed="$2"

  echo "Submitting model=${model}, seed=${seed}"
  sbatch \
    -p "${SLURM_PARTITION}" \
    -t "${SLURM_TIME}" \
    --mem="${SLURM_MEM}" \
    -c "${SLURM_CPUS}" \
    -o "${LOG_DIR}/%x-%j.out" \
    -e "${LOG_DIR}/%x-%j.err" \
    --export=ALL,\
PROJECT_ROOT="${PROJECT_ROOT}",\
MARIN_VENV_ACTIVATE="${MARIN_VENV_ACTIVATE}",\
RUNS_DIR="${RUNS_DIR}",\
PRETRAIN_MODELS="${model}",\
PRETRAIN_SEEDS="${seed}",\
PRETRAIN_MAX_RUNS="${PRETRAIN_MAX_RUNS:-1}",\
PRETRAIN_OVERRIDE_BATCH="${PRETRAIN_OVERRIDE_BATCH:-128}",\
PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM="${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM:-1}",\
PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM="${PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM:-${PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM:-1}}",\
HF_DATASETS_TRUST_REMOTE_CODE="${HF_DATASETS_TRUST_REMOTE_CODE:-1}",\
PRETRAIN_ENABLE_IN_TRAIN_HARNESS="${PRETRAIN_ENABLE_IN_TRAIN_HARNESS:-1}",\
PRETRAIN_ENABLE_FINAL_EVAL="${PRETRAIN_ENABLE_FINAL_EVAL:-1}" \
    "${SBATCH_SCRIPT}"
}

if [[ "${MODE}" == "all" ]]; then
  for model in dense_150m moe_150m dense_300m moe_300m; do
    for seed in 1 2; do
      submit_one "${model}" "${seed}"
    done
  done
  exit 0
fi

if [[ -z "${SEED}" ]]; then
  echo "Usage for single run: bash slurm/submit_pretrain_matrix.sh <model> <seed>"
  echo "Example: bash slurm/submit_pretrain_matrix.sh dense_150m 1"
  exit 1
fi

case "${MODE}" in
  dense_150m|moe_150m|dense_300m|moe_300m) ;;
  *)
    echo "Invalid model '${MODE}'."
    echo "Valid: dense_150m, moe_150m, dense_300m, moe_300m, or 'all'."
    exit 1
    ;;
esac

submit_one "${MODE}" "${SEED}"
