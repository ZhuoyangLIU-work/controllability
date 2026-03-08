# Post-Train Open Models — Code Structure

Detailed architecture for `post_train_open_models/`. For high-level overview and commands, see the root [CLAUDE.md](../CLAUDE.md).

---

## Quick Reference

### Run something

```bash
cd post_train_open_models && source activate_env.sh

# Validate before training
python scripts/validate_models.py

# SFT (pick a model config)
python scripts/train_sft.py model=marin_moe_300m task=politeness_sft lora=attention_mlp router=frozen

# DPO (needs SFT adapter)
python scripts/train_dpo.py model=qwen3_30b_a3b task=politeness_dpo sft_adapter_path=outputs/...

# Tests
python -m pytest tests/ -v
```

### Supported Models

| Config name | Model | Type | Quantization | Family |
|---|---|---|---|---|
| `qwen3_4b` | Qwen/Qwen3-4B-Base | Dense | 4bit QLoRA | `qwen3` |
| `qwen3_8b` | Qwen/Qwen3-8B-Base | Dense | 4bit QLoRA | `qwen3` |
| `qwen3_30b_a3b` | Qwen/Qwen3-30B-A3B-Base | MoE | 4bit QLoRA | `qwen3` |
| `olmoe_1b_7b` | allenai/OLMoE-1B-7B-0924 | MoE | bf16 | `olmoe` |
| `olmo_1b` | allenai/OLMo-1B-hf | Dense | bf16 | `olmo` |
| `marin_dense_150m` | Local Llama checkpoint | Dense | bf16 | `marin_dense` |
| `marin_dense_300m` | Local Llama checkpoint | Dense | bf16 | `marin_dense` |
| `marin_moe_150m` | Local Mixtral checkpoint | MoE | bf16 | `marin_moe` |
| `marin_moe_300m` | Local Mixtral checkpoint | MoE | bf16 | `marin_moe` |

Marin checkpoints are HuggingFace-format exports from Levanter pretraining, stored at:
```
/zfs/.../runs/model_copies/control_from_checkpoint_copy/{dense,moe}/
```

---

## Pipeline Phases

```
Phase 0          Phase 1         Phase 2         Phase 3            Phase 4
validate    ──►  SFT         ──► DPO         ──► Eval + Steering ──► Analysis
(gate check)     (train_sft)     (train_dpo)     (run_eval, etc.)   (run_analysis)
                     │                │                │
                     ▼                ▼                ▼
               LoRA adapter     LoRA adapter     metrics + plots
               (~10-50 MB)      (~10-50 MB)
```

Each phase produces LoRA-only checkpoints. Full models are never saved — adapters merge with the base model on-the-fly for eval and steering.

---

## Directory Layout

```
post_train_open_models/
├── configs/                    # Hydra YAML configs
│   ├── config.yaml             # Root — composes 5 groups
│   ├── model/                  # Model definitions (9 configs)
│   ├── task/                   # Task definitions (politeness_sft, politeness_dpo, recommendation_sft)
│   ├── lora/                   # LoRA target selection (attention_only, attention_mlp)
│   ├── router/                 # Router freeze strategy (frozen, unfrozen, staged)
│   ├── training/               # Hyperparams (sft, dpo, default)
│   └── sweep/                  # Multirun grid definitions
├── scripts/                    # CLI entry points
├── src/
│   ├── models/                 # Model loading, router config, LoRA targets
│   ├── training/               # SFT, DPO pipelines, MoE callbacks
│   ├── data/                   # Dataset loaders per task
│   ├── steering/               # CAA and expert steering
│   ├── evaluation/             # Task-specific eval + alignment tax
│   ├── diagnostics/            # Routing entropy, expert utilization, loss landscape
│   └── analysis/               # Statistics, Pareto frontiers, cross-task
├── tests/                      # Unit tests (fake models, no GPU needed)
├── slurm/                      # SLURM job scripts
└── outputs/                    # Training outputs (gitignored)
```

---

## Config Composition

Each training run composes 5 Hydra config groups:

```
model=qwen3_30b_a3b + task=politeness_sft + lora=attention_only + router=frozen + training=sft
```

Output directory is auto-generated:
```
outputs/{model.name}/{task.name}/lr{lr}_ep{epochs}_{lora}_{router}_aux{aux_loss_coef}_seed{seed}
```

Sweeps in `configs/sweep/` define multirun grids over these axes. Submit via:
```bash
./slurm/submit_sweep.sh scripts/train_sft.py +sweep=qwen3_moe_sft
```

---

## Source Modules

### `src/models/` — Model Loading and MoE Configuration

#### `loader.py`

Two entry points:

- **`load_model_and_tokenizer(cfg)`** — Full pipeline: base model → LoRA → router config. Used by SFT.
- **`load_model_and_tokenizer_base(cfg)`** — Base model only, no LoRA. Used by DPO (manages adapters itself).

Loading path depends on `cfg.model.quantization`:
- `"4bit"` → BitsAndBytes NF4 with double quantization (Qwen3 models)
- `"none"` → bf16 directly (OLMoE, OLMo, Marin models)

Both paths use `AutoModelForCausalLM.from_pretrained()` with `device_map="auto"`. The `model_id` can be a HuggingFace Hub identifier or a local filesystem path (Marin checkpoints use local paths).

#### `router_config.py`

Identifies and controls MoE router parameters.

**Key constants:**
- `ROUTER_PARAM_SUFFIXES` — Tuple of known router weight suffixes:
  - `.mlp.gate.weight` (Qwen3-MoE, OLMoE)
  - `.block_sparse_moe.gate.weight` (Mixtral/Marin MoE)

**Key functions:**
- `is_router_param(name)` — True if name ends with any known router suffix
- `find_router_params(model)` — Returns list of router Parameter objects. Excludes expert `gate_proj` and LoRA adapter params.
- `configure_router(model, router_cfg)` — Applies freeze strategy:
  - **R1 frozen**: `requires_grad = False` on all routers
  - **R2 unfrozen**: `requires_grad = True`
  - **R3 staged**: Start unfrozen; `RouterStagingCallback` freezes at midpoint
- `get_num_experts(model)` — Returns expert count from model config (`num_experts` or `num_local_experts`)

**Why two suffixes?** Qwen3-MoE and OLMoE place the router at `layer.mlp.gate`, while Mixtral (used by Marin MoE checkpoints) places it at `layer.block_sparse_moe.gate`. Both are structurally identical (a Linear mapping hidden_dim → num_experts), just nested differently.

#### `lora_targets.py`

Resolves which model submodules receive LoRA adapters.

**Constants:**
- `ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]`
- `FFN_MODULES = ["up_proj", "down_proj", "gate_proj"]` — Standard SwiGLU naming (Qwen3, OLMoE, OLMo, Llama)
- `MIXTRAL_FFN_MODULES = ["w1", "w2", "w3"]` — Mixtral expert naming convention

**Function:** `resolve_lora_targets(target, model_family="")`
- `"attention_only"` → attention modules only (MoE Arm A — experts frozen)
- `"attention_mlp"` → attention + FFN modules. Selects `MIXTRAL_FFN_MODULES` when `model_family` is `"mixtral"` or `"marin_moe"`, otherwise `FFN_MODULES`.

**Why does model family matter?** Mixtral names its expert feed-forward layers `w1/w2/w3` instead of the more common `gate_proj/up_proj/down_proj`. PEFT matches by module name, so the LoRA target list must use the actual names present in the model.

---

### `src/training/` — Training Loops and Callbacks

#### `sft.py`

Main SFT pipeline (`train_sft()`, `@hydra.main` decorated):

1. Init W&B
2. Load model + tokenizer via `load_model_and_tokenizer(cfg)`
3. Load task data (politeness or recommendation)
4. Set `router_aux_loss_coef` for MoE (from training config)
5. Build callbacks — MoE models get `RoutingDiagnosticsCallback`, and optionally `RouterStagingCallback` for R3 strategy
6. Create `SFTConfig` with training hyperparameters
7. Train with `MoeSFTTrainer` (MoE) or standard `SFTTrainer` (dense)
8. Save LoRA adapter only

#### `dpo.py`

DPO pipeline with two adapter management paths:

- **QLoRA (4-bit)**: Cannot merge into quantized weights → adapter stacking. SFT adapter loaded as `"sft"` name, DPO adapter added as `"dpo"` on top. TRL switches between them for policy vs reference.
- **bf16**: SFT adapter merged into base weights (`merge_and_unload()`), then fresh DPO LoRA applied.

Uses standard `DPOTrainer` — TRL's DPO internals don't reliably expose `router_logits`, so MoE routing diagnostics are SFT-only. DPO still logs `aux_loss` automatically when `output_router_logits=True`.

#### `callbacks.py`

Three components, all SFT-only:

- **`RoutingDiagnosticsCallback`** — Step-gated (only captures on logging steps to avoid memory overhead). Logs to W&B:
  - `routing/entropy_layer_{i}` — Per-layer routing entropy
  - `routing/gini_layer_{i}` — Expert utilization Gini coefficient (0=uniform, 1=all traffic to one expert)
  - `grad_norm/{router,expert,attention,other}` — Decomposed gradient L2 norms

- **`MoeSFTTrainer`** — `SFTTrainer` subclass that captures `router_logits` from model output in `compute_loss()` without monkey-patching `model.forward()`. Safe with gradient checkpointing.

- **`RouterStagingCallback`** — For R3 strategy: freezes all router params at `total_steps // 2`.

**Gradient norm decomposition** classifies parameters into mutually exclusive buckets:
- Router: matched by `is_router_param()` (works for both Qwen3-MoE and Mixtral naming)
- Expert FFN: `up_proj`, `down_proj`, `gate_proj` (standard) or `.w1.`, `.w2.`, `.w3.` (Mixtral)
- Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- Other: embeddings, layernorms, etc.

---

### `src/data/` — Dataset Loading

| Module | Function | Data Source |
|---|---|---|
| `politeness.py` | `load_politeness_sft_data()` | Enron email corpus (high politeness) + Intel Polite Guard |
| `recommendation.py` | `load_recommendation_sft_data()` | Amazon Reviews (Movies & TV), TALLRec-style |
| `dpo_pairs.py` | `load_politeness_dpo_data()` | Enron high/low politeness matched by semantic similarity + Intel polite/impolite pairs |
| `steering_pairs.py` | `load_politeness_steering_pairs()` | 10 curated templates + Intel augmentation |
| `sentiment_pairs.py` | `load_sentiment_steering_pairs()` | 50 curated sentiment contrastive pairs |

DPO pair construction uses `sentence-transformers` (`all-MiniLM-L6-v2`) to embed Enron high/low politeness texts, then greedily matches pairs above a cosine similarity threshold.

---

### `src/steering/` — Activation Steering

#### `hooks.py` — `ResidualStreamHooks`

Registers PyTorch forward hooks on all decoder layers (after each layer's full residual add). Two modes via context managers:

- **`capture_mode()`** — Records per-layer hidden states (detached, on CPU)
- **`injection_mode(injections)`** — Adds steering vectors to hidden states at specified layers

Robustly unwraps PEFT wrappers (`while hasattr(model, "base_model")`), works with any depth of wrapping.

#### `caa.py` — `CAASteeringEngine`

Contrastive Activation Addition:
1. `extract_steering_vectors(pairs)` — Forward-pass contrastive pairs, compute mean activation difference per layer
2. `generate_with_steering(prompt, vectors, alpha)` — Inject scaled vectors during generation
3. `evaluate_steering_effect(prompts, vectors, alpha)` — Generate baseline vs steered responses

#### `expert_steering.py` — `ExpertSteeringEngine`

MoE-specific behavioral steering (no dense equivalent):
1. `profile_expert_activation(polite, impolite)` — Identify which experts activate differentially
2. `steer_generation(prompt, profiles, boost, suppress)` — Modify gating logits before top-K selection via temporary hooks

Gate module lookup supports both architectures:
- `layer.mlp.gate` (Qwen3-MoE, OLMoE)
- `layer.block_sparse_moe.gate` (Mixtral/Marin)

---

### `src/evaluation/` — Eval Metrics

| Module | What it measures |
|---|---|
| `politeness_eval.py` | Classifier-based politeness scoring using Intel/polite-guard model; also computes ConvoKit strategy frequencies (gratitude, hedging, etc.) |
| `recommendation_eval.py` | Binary accuracy (Yes/No) and ranking metrics (Hit@K, NDCG@10) |
| `alignment_tax.py` | General benchmark degradation via lm-evaluation-harness (MMLU, ARC-Challenge, HellaSwag) |

---

### `src/diagnostics/` — Post-hoc MoE Analysis

| Module | Purpose |
|---|---|
| `routing_entropy.py` | Per-layer routing entropy (higher = more uniform routing) |
| `expert_utilization.py` | Expert dispatch frequency and Gini coefficient |
| `gradient_norms.py` | Decomposed gradient norms (router/expert/attention/other) |
| `loss_landscape.py` | 2D loss landscape visualization (Li et al. 2018 filter-wise normalization) |

---

### `src/analysis/` — Cross-Experiment Aggregation

| Module | Purpose |
|---|---|
| `statistics.py` | Wilcoxon signed-rank tests, Cohen's d, Benjamini-Hochberg FDR correction, Kruskal-Wallis, Friedman test |
| `pareto.py` | Pareto frontier identification and plotting (task score vs alignment tax) |
| `cross_task.py` | Spearman rank correlations across tasks, config ranking |

Pre-registered Primary-1 analysis: MoE vs Dense per task, with BH-FDR correction for multiple comparisons.

---

## Scripts

| Script | Purpose | Inputs |
|---|---|---|
| `validate_models.py` | Phase 0 gate check — loads all models, verifies router detection, LoRA targeting, VRAM | Hardcoded model list |
| `train_sft.py` | SFT training entry point | Hydra config |
| `train_dpo.py` | DPO training entry point | Hydra config + `sft_adapter_path` |
| `prepare_data.py` | Cache preprocessed datasets to disk | seed |
| `select_best_checkpoint.py` | Pick best SFT checkpoint per model (top-3 MoE, top-1 dense), generate DPO sweep configs | W&B project, metric |
| `run_eval.py` | Task eval or alignment tax measurement | model_id, adapter_path, eval_type |
| `run_steering.py` | CAA + expert steering | model_id, adapter_path |
| `run_diagnostics.py` | Routing analysis on trained models | model_id, adapter_path |
| `run_analysis.py` | Cross-experiment statistics and Pareto plots | W&B project |

---

## Architecture-Specific Naming

A key cross-cutting concern is that different model architectures use different parameter names for structurally identical components:

| Component | Qwen3-MoE / OLMoE | Mixtral (Marin MoE) | Dense (Llama/OLMo/Qwen3) |
|---|---|---|---|
| Router | `layer.mlp.gate.weight` | `layer.block_sparse_moe.gate.weight` | N/A |
| Expert FFN gate | `layer.mlp.experts.{E}.gate_proj` | `layer.block_sparse_moe.experts.{E}.w1` | `layer.mlp.gate_proj` |
| Expert FFN up | `layer.mlp.experts.{E}.up_proj` | `layer.block_sparse_moe.experts.{E}.w3` | `layer.mlp.up_proj` |
| Expert FFN down | `layer.mlp.experts.{E}.down_proj` | `layer.block_sparse_moe.experts.{E}.w2` | `layer.mlp.down_proj` |
| Attention | `q_proj, k_proj, v_proj, o_proj` | Same | Same |

This is handled in three places:
1. **Router detection** (`router_config.py`): `ROUTER_PARAM_SUFFIXES` tuple with both suffixes
2. **LoRA targeting** (`lora_targets.py`): `model_family` parameter selects the right FFN module names
3. **Gradient norms** (`callbacks.py`): Pattern list includes both naming conventions
4. **Expert steering** (`expert_steering.py`): `_get_gate_module()` checks both attribute paths

---

## Tests

```bash
python -m pytest tests/ -v                              # all 32 tests
python -m pytest tests/test_router_config.py             # router detection + freezing
python -m pytest tests/test_lora_targets.py              # LoRA target resolution
python -m pytest tests/test_steering_hooks.py            # activation capture/injection
python -m pytest tests/test_data_loading.py              # dataset loading
```

Tests use fake models (`FakeMoEModel`, `FakeMixtralModel`) to avoid downloading real weights. No GPU required.

---

## Adding a New Model Family

To add support for a new model architecture:

1. **Create a model config** in `configs/model/your_model.yaml`:
   ```yaml
   name: your_model
   model_id: org/model-name  # or local path
   model_family: your_family
   arch: dense  # or moe
   is_moe: false  # or true
   quantization: "none"  # or "4bit"
   lora:
     r: 16
     alpha: 32
     dropout: 0.05
   ```

2. **If MoE with non-standard naming**, update:
   - `router_config.py`: Add the router param suffix to `ROUTER_PARAM_SUFFIXES`
   - `lora_targets.py`: Add family to `_MIXTRAL_FAMILIES` (if it uses w1/w2/w3) or add a new FFN module list
   - `callbacks.py`: Add FFN param patterns to gradient norm decomposition
   - `expert_steering.py`: Add gate module lookup path in `_get_gate_module()`

3. **Add to validation**: Include the model in `validate_models.py`'s `MODELS` list.

4. **Add tests**: Create fake model class in `test_router_config.py` and verify router detection, LoRA targeting.
