#!/bin/bash
# Orchestrate Hydra multirun sweeps on SLURM.
#
# Usage:
#   ./slurm/submit_sweep.sh scripts/train_sft.py +sweep=qwen3_moe_sft
#   ./slurm/submit_sweep.sh scripts/train_dpo.py +sweep=generated/dpo_qwen3_30b_a3b
#
# Hydra's submitit launcher handles SLURM job submission automatically.
# This script is a convenience wrapper that sets up the environment.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

if [ -f "$PROJECT_DIR/.env" ]; then
    source "$PROJECT_DIR/.env"
fi

if [ $# -lt 1 ]; then
    echo "Usage: $0 <script> [hydra_args...]"
    echo "Example: $0 scripts/train_sft.py +sweep=qwen3_moe_sft"
    exit 1
fi

SCRIPT="$1"
shift

mkdir -p logs

echo "Submitting sweep: python $SCRIPT $@"
echo "Project dir: $PROJECT_DIR"
echo "W&B project: ${WANDB_PROJECT:-moe-vs-dense-posttrain}"

# Hydra submitit launcher will submit SLURM jobs
python "$SCRIPT" --multirun \
    hydra/launcher=submitit_slurm \
    "$@"

echo "Sweep submitted. Check jobs with: squeue -u $USER"
