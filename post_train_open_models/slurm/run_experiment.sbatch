#!/bin/bash
#SBATCH --job-name=posttrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=GPU_MODEL:A40
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR"
mkdir -p logs

if [ -f "$PROJECT_DIR/.env" ]; then
    source "$PROJECT_DIR/.env"
fi

if [ -f "$PROJECT_DIR/activate_env.sh" ]; then
    source "$PROJECT_DIR/activate_env.sh"
fi

# Hydra handles config via command line args passed by submitit launcher
python "$@"
