#!/usr/bin/env bash
set -e

if [ -n "${ZSH_VERSION:-}" ]; then
  SCRIPT_PATH="${(%):-%N}"
elif [ -n "${BASH_SOURCE:-}" ]; then
  SCRIPT_PATH="${BASH_SOURCE[0]}"
else
  SCRIPT_PATH="$0"
fi

ROOT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
LLM_ROOT="${LLM_ROOT:-$(cd "${ROOT_DIR}/.." && pwd)}"
PROJECT_VENV_ACTIVATE="${ROOT_DIR}/.venv/bin/activate"
SIBLING_MARIN_VENV_ACTIVATE="${LLM_ROOT}/marin/.venv/bin/activate"
MARIN_VENV_ACTIVATE="${MARIN_VENV_ACTIVATE:-${SIBLING_MARIN_VENV_ACTIVATE}}"

if [[ -f "${PROJECT_VENV_ACTIVATE}" ]]; then
  source "${PROJECT_VENV_ACTIVATE}"
  ACTIVE_VENV="${PROJECT_VENV_ACTIVATE}"
elif [[ -f "${MARIN_VENV_ACTIVATE}" ]]; then
  source "${MARIN_VENV_ACTIVATE}"
  ACTIVE_VENV="${MARIN_VENV_ACTIVATE}"
else
  echo "No virtualenv activate script found."
  echo "Tried:"
  echo "  - ${PROJECT_VENV_ACTIVATE}"
  echo "  - ${MARIN_VENV_ACTIVATE}"
  exit 1
fi

if [[ -f "${ROOT_DIR}/.env.marin" ]]; then
  source "${ROOT_DIR}/.env.marin"
else
  echo "Missing ${ROOT_DIR}/.env.marin"
  exit 1
fi

echo "Activated venv: ${ACTIVE_VENV}"
echo "Loaded env vars from ${ROOT_DIR}/.env.marin"
