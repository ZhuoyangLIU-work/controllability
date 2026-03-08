#!/bin/bash
#SBATCH --job-name=validate_models
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="GPU_MODEL:A40"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/validate_%j.out
#SBATCH --error=logs/validate_%j.err

set -euo pipefail

PROJECT_DIR="/yen/projects/students/zyliu-forestpub/llm_sparsity_alignment/project/post_train_open_models"
cd "$PROJECT_DIR"

# Activate venv directly (avoid activate_env.sh shell compat issues)
source "$PROJECT_DIR/.venv/bin/activate"

# Load credentials
if [[ -f "$PROJECT_DIR/.env" ]]; then
    source "$PROJECT_DIR/.env"
fi

export PYTHONPATH="$PROJECT_DIR"

echo "=== GPU Info ==="
nvidia-smi
echo ""
echo "Python: $(which python) ($(python --version 2>&1))"
echo ""

echo "=== Running Phase 0 Validation ==="
python scripts/validate_models.py
