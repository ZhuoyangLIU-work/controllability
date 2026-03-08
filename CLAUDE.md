# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project comparing MoE (Mixture of Experts) vs dense LLM architectures for post-training alignment. Two phases:

1. **Marin pretraining** (`marin_experiments/`): JAX/Levanter-based pretraining of matched dense/MoE models (150M, 300M) on 4×A40 GPUs via SLURM. Uses the [Marin](https://github.com/marin-community/marin) framework with a sibling venv at `$LLM_ROOT/marin/.venv`.

2. **Post-training on open models** (`post_train_open_models/`): PyTorch/HuggingFace-based SFT, DPO, and activation steering on Qwen3 (dense 4B/8B, MoE 30B-A3B), OLMoE/OLMo pairs, and Marin pretrained checkpoints (dense Llama 150M/300M, MoE Mixtral 150M/300M). Uses TRL + PEFT + Hydra configs. Has its own `.venv` (Python 3.11).

Tasks: politeness (style alignment) and personalized recommendation (capability alignment).

## Environment Setup

### Marin pretraining
```bash
source ./activate_marin_env.sh   # activates venv + loads .env.marin (W&B, HF tokens)
```

### Post-training
```bash
cd post_train_open_models
source ./activate_env.sh          # activates .venv + loads .env
```

## Common Commands

### Marin pretraining
```bash
# Submit all 8 runs (dense/moe × 150m/300m × seed 1,2)
bash slurm/submit_pretrain_matrix.sh all

# Submit single run
bash slurm/submit_pretrain_matrix.sh dense_150m 1
```

### Post-training (from `post_train_open_models/`)
```bash
# Validate models before training (Phase 0 gate check)
python scripts/validate_models.py

# SFT training (single run)
python scripts/train_sft.py model=qwen3_30b_a3b task=politeness_sft router=frozen

# DPO training
python scripts/train_dpo.py model=qwen3_30b_a3b task=politeness_dpo

# Hydra sweep via SLURM
./slurm/submit_sweep.sh scripts/train_sft.py +sweep=qwen3_moe_sft

# Evaluation
python scripts/run_eval.py --model_id Qwen/Qwen3-30B-A3B-Base --adapter_path outputs/... --eval_type politeness
python scripts/run_eval.py --eval_type alignment_tax --model_id ... --adapter_path ...

# Steering
python scripts/run_steering.py
python scripts/run_diagnostics.py
python scripts/run_analysis.py
```

### Tests
```bash
cd post_train_open_models
python -m pytest tests/              # all tests
python -m pytest tests/test_router_config.py  # single test file
python -m pytest tests/test_router_config.py::test_find_router_params_correct_count  # single test
```

## Architecture (post_train_open_models)

### Module layout
- `scripts/` — CLI entry points: `train_sft.py`, `train_dpo.py`, `run_eval.py`, `run_steering.py`, `run_diagnostics.py`, `run_analysis.py`, `validate_models.py`, `prepare_data.py`, `select_best_checkpoint.py`
- `src/models/` — model loading (`loader.py`), router freeze config (`router_config.py`), LoRA target resolution (`lora_targets.py`)
- `src/training/` — SFT/DPO pipelines (`sft.py`, `dpo.py`) and MoE callbacks (`callbacks.py`)
- `src/data/` — dataset loaders per task (politeness, recommendation, DPO pairs, steering pairs)
- `src/steering/` — CAA engine (`caa.py`), residual stream hooks (`hooks.py`), expert steering (`expert_steering.py`)
- `src/evaluation/` — politeness eval, recommendation eval, alignment tax measurement
- `src/diagnostics/` — routing entropy, expert utilization, gradient norms, loss landscape
- `src/analysis/` — cross-task statistics, Pareto analysis
- `configs/` — Hydra YAML configs (model, task, lora, router, training, sweep)

For detailed code structure (class responsibilities, data flow diagram, config composition), see [`post_train_open_models/CODE_STRUCTURE.md`](post_train_open_models/CODE_STRUCTURE.md).

### Key design patterns

**Router vs expert gate disambiguation**: Router params are identified by `ROUTER_PARAM_SUFFIXES` in `src/models/router_config.py` — a tuple covering both `.mlp.gate.weight` (Qwen3-MoE, OLMoE) and `.block_sparse_moe.gate.weight` (Mixtral/Marin). Expert SwiGLU gates (`.gate_proj.weight` or `.w1.weight`) are excluded by exact suffix matching.

**MoE diagnostics are SFT-only**: `MoeSFTTrainer` captures `router_logits` in `compute_loss`; DPO uses standard `DPOTrainer`. DPO still logs `aux_loss` automatically.

**LoRA-only checkpoints**: Only adapter weights are saved (~10-50MB). Merge with base model on-the-fly for eval/steering via `PeftModel.from_pretrained()`.

**Hydra config composition**: Each run combines 5 config groups — `model`, `task`, `lora`, `router`, `training`. Sweeps defined in `configs/sweep/`.

### Model families
| Config | Model ID | Quantization | Type | Family |
|--------|----------|-------------|------|--------|
| qwen3_4b | Qwen/Qwen3-4B-Base | 4bit QLoRA | Dense | qwen3 |
| qwen3_8b | Qwen/Qwen3-8B-Base | 4bit QLoRA | Dense | qwen3 |
| qwen3_30b_a3b | Qwen/Qwen3-30B-A3B-Base | 4bit QLoRA | MoE | qwen3 |
| olmoe_1b_7b | allenai/OLMoE-1B-7B-0924 | bf16 | MoE | olmoe |
| olmo_1b | allenai/OLMo-1B-hf | bf16 | Dense | olmo |
| marin_dense_150m | Local Llama checkpoint | bf16 | Dense | marin_dense |
| marin_dense_300m | Local Llama checkpoint | bf16 | Dense | marin_dense |
| marin_moe_150m | Local Mixtral checkpoint | bf16 | MoE | marin_moe |
| marin_moe_300m | Local Mixtral checkpoint | bf16 | MoE | marin_moe |

Marin checkpoints are HuggingFace-format exports from Levanter pretraining, stored at `/zfs/.../runs/model_copies/control_from_checkpoint_copy/{dense,moe}/`. The `model_family` field determines architecture-specific behavior (LoRA FFN targets, router param naming).

## Infrastructure

- **Cluster**: Yen SLURM, `gpu` partition, 64 CPUs, 250GB RAM per node
  - **yen-gpu1**: 4× A30 (24GB each)
  - **yen-gpu2, yen-gpu3**: 4× A40 (48GB each)
  - GPUs are registered generically (`--gres=gpu:1`); use `--constraint=GPU_MODEL:A40` to target A40s (required for large models like Qwen3-30B)
- **Storage**: `/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/`
- **Runs**: `$LLM_ROOT/runs/` (Marin), `post_train_open_models/outputs/` (post-train)
- **Logging**: W&B project `moe-vs-dense-posttrain`
- **Credentials**: `.env.marin` (project root) and `.env` (post_train_open_models) — both gitignored

## Sensitive Files

`.env.marin` contains `WANDB_API_KEY` and `HF_TOKEN`. Never commit credentials. The `.gitignore` covers `.env.marin` but verify before staging.
