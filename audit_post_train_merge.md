# Merged Audit: post_train_open_models

Audit date: 2026-03-06
Refactor completed: 2026-03-07
Scope: `post_train_open_models/src/`, `tests/`, `scripts/`, `configs/`
Sources: Claude audit + GPT audit, cross-verified against source code

---

## Severity Guide

- **CRITICAL** -- blocks the pipeline from running at all, or silently produces meaningless results
- **HIGH** -- produces incorrect behavior that invalidates a phase of the experiment
- **MEDIUM** -- incorrect diagnostics or partial breakage in a secondary path
- **LOW** -- cosmetic, fragile, or theoretically reachable but unlikely in normal use

---

## CRITICAL Bugs

### C1. SFT `metric_for_best_model` references a metric the trainer never computes
**Files**: `src/training/sft.py:89`, `configs/task/politeness_sft.yaml:4`

**STATUS: FIXED** -- Changed `primary_metric` to `"eval_loss"` in both `politeness_sft.yaml` and `recommendation_sft.yaml`. Best checkpoint selected by lowest eval loss. Future enhancement: add `compute_metrics` callback with `PolitenessEvaluator` for objective-aware selection.

### C2. `prepare_data.py` imports functions that no longer exist
**File**: `scripts/prepare_data.py`

**STATUS: FIXED** -- Removed `load_enron_high_politeness` import. Fixed `load_intel_polite_guard` call to use `labels=["polite", "somewhat polite"]`. Added recommendation test data preparation block.

### C3. Inconsistent Intel Polite Guard label casing across modules
**Files**: `src/data/dpo_pairs.py`, `src/data/steering_pairs.py`

**STATUS: FIXED** -- All modules now use lowercase labels (`"polite"`, `"impolite"`). Dataset confirmed to use lowercase labels (20k each).

### C4. Politeness SFT data formatting creates an echo task
**File**: `src/data/politeness.py`

**STATUS: FIXED** -- Changed to generic prompt: `"Respond politely to a message.\n\n{x['text']}"`. No longer echoes input as both prompt context and response.

### C5. Phase 3.5 checkpoint selection cannot find SFT runs
**Files**: `src/training/sft.py`, `scripts/run_eval.py`

**STATUS: FIXED** -- (1) Added `"sft"` tag to W&B runs in `sft.py`. (2) Added `--wandb_run_id` flag to `run_eval.py` that resumes the training run and syncs eval metrics to W&B summary. (3) SFT saves `wandb_run_id.txt` to output dir.

### C6. DPO dataset lacks shared prompt field
**File**: `src/data/dpo_pairs.py`

**STATUS: FIXED** -- Added `DPO_PROMPT = "Respond politely to a message.\n\n"` to both Enron and Intel pair dicts.

### C7. Recommendation evaluation is not wired end-to-end
**Files**: `scripts/prepare_data.py`, `scripts/run_eval.py`

**STATUS: PARTIALLY FIXED** -- `prepare_data.py` now creates `data/recommendation_test`. Response extraction fixed to use token-level slicing. However, ranking dataset positive-item extraction bug in `recommendation.py:171-176` and tie-breaking issue in `recommendation_eval.py:89` remain (see Open Issues below).

---

## HIGH Bugs

### H1. `run_analysis.py` uses placeholder alignment tax formula
**File**: `scripts/run_analysis.py`

**STATUS: FIXED** -- Now calls `compute_alignment_tax()` from `alignment_tax.py` using pre-computed base model benchmarks from `configs/base_benchmarks.json`. Note: `base_benchmarks.json` must be created by running alignment tax eval on base models before Pareto analysis will work.

### H2. `run_analysis.py` statistical design does not match preregistered comparison
**File**: `scripts/run_analysis.py`

**STATUS: FIXED** -- Replaced flat MoE-vs-dense grouping with config-matched pairs: `(qwen3_4b, qwen3_30b_a3b)`, `(olmo_1b, olmoe_1b_7b)`, `(marin_dense_300m, marin_moe_300m)`, `(marin_dense_150m, marin_moe_150m)`.

### H3. `gradient_norms.py` misclassifies Mixtral/Marin expert FFN params
**File**: `src/diagnostics/gradient_norms.py`

**STATUS: FIXED** -- Added `.w1.`, `.w2.`, `.w3.` patterns to expert FFN classification.

---

## MEDIUM Issues

### M1. `model.print_trainable_parameters()` returns None in log message
**File**: `src/models/loader.py`

**STATUS: FIXED** -- Replaced with manual parameter counting: `trainable:,` / `total:,` format via logger.

### M2. Response extraction via string slicing is fragile
**Files**: `src/evaluation/recommendation_eval.py`

**STATUS: FIXED** -- Both `evaluate_binary_accuracy` and `evaluate_ranking` now use token-level slicing: `out[0, inputs.input_ids.shape[1]:]`.

### M3. Polite Guard class index assumption is unverified
**File**: `src/evaluation/politeness_eval.py`

**STATUS: FIXED** -- Verified id2label: `{0: 'polite', 1: 'somewhat polite', 2: 'neutral', 3: 'impolite'}`. Now uses `probs[:, 0] + probs[:, 1]` (polite + somewhat polite combined).

### M4. `validate_models.py` tests a different checkpoint than configs use
**File**: `scripts/validate_models.py`

**STATUS: FIXED** -- Updated to `step-7629` for dense_300m. Added entries for marin_dense_150m and marin_moe_150m.

### M5. In-place tensor modification in steering hook
**File**: `src/steering/expert_steering.py`

**STATUS: FIXED** -- Changed `logits = output` to `logits = output.clone()`.

---

## LOW Issues

### L1. `sft_adapter_path` not defined in default config
**File**: `src/training/dpo.py`

**STATUS: FIXED** -- Added config guard with helpful `ValueError` message before first use.

### L2. Cohen's d uses population std
**File**: `src/analysis/statistics.py`

**STATUS: FIXED** -- Changed to `a.std(ddof=1)` and `b.std(ddof=1)`.

### L3. Unused import
**File**: `src/diagnostics/loss_landscape.py`

**STATUS: FIXED** -- Removed `import copy`.

### L4. Duplicated `compute_gini`
**Files**: `src/training/callbacks.py`, `src/diagnostics/expert_utilization.py`

**STATUS: FIXED** -- `callbacks.py` now imports `compute_gini` from `src/diagnostics/expert_utilization.py`.

### L5. ConvoKit import wasted
**File**: `src/evaluation/politeness_eval.py`

**STATUS: FIXED** -- Removed unused `TextParser` import block.

---

## Open Issues (not yet addressed)

### O1. DPO entrypoint does not default to DPO-specific config
**File**: `configs/config.yaml`

The Hydra root config defaults to `task: politeness_sft` and `training: sft`. Running `scripts/train_dpo.py` without overriding both `task=politeness_dpo` and `training=dpo` will inherit SFT config values. The documented DPO command only overrides `task=politeness_dpo`, missing `training=dpo`.

**Severity**: LOW (user error, not a silent data bug). The `sft_adapter_path` guard (L1 fix) will catch the most dangerous misconfiguration.

### O2. Alignment-tax evaluation is likely infeasible for QLoRA models
**File**: `src/evaluation/alignment_tax.py:45`

`lm_eval` CLI is called with `dtype=bfloat16` and no quantization support. Loading a 30B Qwen MoE base model in bf16 plus adapter exceeds single A40 (48GB) budget. This contradicts the project's QLoRA strategy.

**Severity**: HIGH risk for the largest models. Needs a quantized lm_eval path or multi-GPU eval.

### O3. Diagnostics use hardcoded dummy prompts
**File**: `scripts/run_diagnostics.py:48-52`

Router diagnostics run on 3 hardcoded prompts rather than the actual evaluation distribution. `compute_loss_landscape` is imported but never called.

**Severity**: MEDIUM. Diagnostic outputs are illustrative only, not experiment-grade.

### O4. Recommendation ranking dataset has data extraction bugs
**Files**: `src/data/recommendation.py:171-176`, `src/evaluation/recommendation_eval.py:89`

- Positive ranking candidate is derived by `row["text"].split('"')[1]`, which extracts the first quoted history title, not the held-out candidate.
- Ranking ties are broken using the ground-truth label (`-x[1]`), which overstates quality.

**Severity**: HIGH for the recommendation ranking evaluation path.

### O5. QLoRA router strategies may not give valid training gradients
**Files**: `src/models/loader.py`, `src/models/router_config.py`

For 4-bit quantized models, toggling `requires_grad` on base router weights may not produce valid gradients without `prepare_model_for_kbit_training` or a separate adapter mechanism. This is a design risk for MoE router ablations on QLoRA models.

**Severity**: HIGH risk, not yet verified empirically.

### O6. `base_benchmarks.json` does not yet exist
**File**: `configs/base_benchmarks.json`

The Pareto analysis in `run_analysis.py` requires pre-computed base model benchmark results. This file must be created by running alignment tax eval on all base models before analysis can proceed.

**Severity**: Blocks Pareto analysis. Not a code bug, just a prerequisite step.

---

## Test Status

**35/35 tests pass** (up from 32 before refactor).

Changes:
- `test_router_config.py`: Fixed tautological LoRA exclusion test (now adds actual LoRA params)
- `test_data_loading.py`: Added 4 new tests with mocked Intel data (label filtering, no-echo, DPO pairs, steering pairs). Removed 1 placeholder test.
- Mixtral model tests added to `test_router_config.py` (pre-existing, verified passing)

**Still missing**:
- Integration smoke test for SFT pipeline
- Tests for `prepare_data.py`, `run_eval.py`, `select_best_checkpoint.py`, `run_analysis.py`
- End-to-end DPO test

---

## Config Consistency

- 5-group Hydra composition (model, task, lora, router, training) is sound
- All 9 model configs have consistent fields
- W&B tags now include phase identifier (`"sft"` / `"dpo"`)
- `primary_metric` set to `eval_loss` for both politeness and recommendation SFT tasks
