#!/usr/bin/env bash
# Activate the post_train_open_models virtual environment and load credentials.
set -e

if [ -n "${ZSH_VERSION:-}" ]; then
  SCRIPT_PATH="${(%):-%N}"
elif [ -n "${BASH_SOURCE:-}" ]; then
  SCRIPT_PATH="${BASH_SOURCE[0]}"
else
  SCRIPT_PATH="$0"
fi

ROOT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"

# Activate venv
if [[ -f "${ROOT_DIR}/.venv/bin/activate" ]]; then
  source "${ROOT_DIR}/.venv/bin/activate"
else
  echo "No venv found at ${ROOT_DIR}/.venv/"
  echo "Create it with: python -m venv .venv && pip install -e ."
  exit 1
fi

# Load credentials
if [[ -f "${ROOT_DIR}/.env" ]]; then
  source "${ROOT_DIR}/.env"
else
  echo "Warning: No .env file found. Copy from .env.example and fill in your tokens."
fi

echo "Activated: $(which python) ($(python --version))"
echo "HF_TOKEN: ${HF_TOKEN:+set}"
echo "WANDB_API_KEY: ${WANDB_API_KEY:+set}"
