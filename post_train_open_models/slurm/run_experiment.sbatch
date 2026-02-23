#!/bin/bash
#SBATCH --job-name=posttrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Load environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if [ -f "$PROJECT_DIR/.env" ]; then
    source "$PROJECT_DIR/.env"
fi

# Activate conda/venv if needed
if [ -f "$PROJECT_DIR/activate_env.sh" ]; then
    source "$PROJECT_DIR/activate_env.sh"
fi

cd "$PROJECT_DIR"
mkdir -p logs

# Hydra handles config via command line args passed by submitit launcher
python "$@"
