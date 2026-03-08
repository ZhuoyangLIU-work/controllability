# Refactor Plan: post_train_open_models

Based on: `audit_post_train_merge.md`
Ordering principle: dependency-first (downstream fixes depend on upstream data/config being correct)

**Status: Phases 1-5 COMPLETED (2026-03-07). 35/35 tests pass.**

---

## Phase 1: Data Foundation (blocks everything else) -- COMPLETED

All training, evaluation, and analysis depend on correct data loading.

### 1.1 Fix Intel Polite Guard label casing [C3] -- DONE
- `src/data/dpo_pairs.py`: `"Polite"` / `"Impolite"` -> `"polite"` / `"impolite"`
- `src/data/steering_pairs.py`: `"Polite"` / `"Impolite"` -> `"polite"` / `"impolite"`

### 1.2 Fix politeness SFT data formatting (echo task) [C4] -- DONE
- Changed to `"Respond politely to a message.\n\n{x['text']}"` (generic prompt, polite text as response)

### 1.3 Fix `prepare_data.py` stale imports [C2] -- DONE
- Removed `load_enron_high_politeness` import
- Fixed `load_intel_polite_guard` call: `labels=["polite", "somewhat polite"]`
- Added recommendation test data block

### 1.4 Wire recommendation test data [C7] -- DONE
- `prepare_data.py` now creates `data/recommendation_test` via `load_recommendation_sft_data()`

### 1.5 Add `prompt` field to DPO pairs [C6] -- DONE
- Added `DPO_PROMPT = "Respond politely to a message.\n\n"` to both Enron and Intel pair construction

---

## Phase 2: Training Pipeline Fixes -- COMPLETED

### 2.1 Fix SFT `metric_for_best_model` [C1] -- DONE
- Changed `politeness_sft.yaml` and `recommendation_sft.yaml`: `primary_metric: "eval_loss"`
- Future enhancement: `compute_metrics` callback with `PolitenessEvaluator`

### 2.2 Add `"sft"` tag to SFT W&B runs [C5 part 1] -- DONE
- `sft.py`: `tags=list(cfg.wandb.tags) + ["sft"]`

### 2.3 Sync eval metrics to W&B [C5 part 2] -- DONE
- SFT saves `wandb_run_id.txt` to output dir
- `run_eval.py` accepts `--wandb_run_id`, resumes training run, updates `wandb.summary`

### 2.4 Add config guard for `sft_adapter_path` [L1] -- DONE
- `dpo.py`: `ValueError` raised if `sft_adapter_path` missing or None

---

## Phase 3: Evaluation & Analysis Fixes -- COMPLETED

### 3.1 Fix alignment tax formula in `run_analysis.py` [H1] -- DONE
- Uses `compute_alignment_tax()` with base benchmarks from `configs/base_benchmarks.json`
- Prerequisite: `base_benchmarks.json` must be created by running alignment tax eval on base models

### 3.2 Fix statistical comparison design in `run_analysis.py` [H2] -- DONE
- Config-matched pairs: `(qwen3_4b, qwen3_30b_a3b)`, `(olmo_1b, olmoe_1b_7b)`, `(marin_dense_300m, marin_moe_300m)`, `(marin_dense_150m, marin_moe_150m)`

### 3.3 Verify Polite Guard class index [M3] -- DONE
- Verified: `{0: 'polite', 1: 'somewhat polite', 2: 'neutral', 3: 'impolite'}`
- Now uses `probs[:, 0] + probs[:, 1]` for combined polite + somewhat polite score

### 3.4 Fix response extraction in recommendation eval [M2] -- DONE
- Token-level slicing: `out[0, inputs.input_ids.shape[1]:]`

---

## Phase 4: Diagnostics & Code Quality -- COMPLETED

### 4.1 Fix `gradient_norms.py` for Mixtral/Marin [H3] -- DONE
### 4.2 Fix `loader.py` print_trainable_parameters [M1] -- DONE
### 4.3 Fix in-place tensor modification in steering [M5] -- DONE
### 4.4 Sync `validate_models.py` with configs [M4] -- DONE
### 4.5 Deduplicate `compute_gini` [L4] -- DONE
### 4.6 Fix Cohen's d std [L2] -- DONE
### 4.7 Clean up dead code [L3, L5] -- DONE

---

## Phase 5: Test Hardening -- COMPLETED

### 5.1 Fix tautological LoRA exclusion test -- DONE
- Adds fake LoRA submodule on router gate, asserts exclusion

### 5.2 Add data loading tests -- DONE
- 4 new tests with mocked Intel data: label filtering, no-echo, DPO pairs, steering pairs

### 5.3 Integration smoke test -- DEFERRED
- Would require complex mocking of model + trainer; deferred to when training infrastructure is more stable

---

## Remaining Work (not in original plan)

These items were identified during the refactor or from the GPT audit and remain unaddressed:

| Issue | Severity | Description |
|-------|----------|-------------|
| O1 | LOW | DPO entrypoint defaults to SFT config groups (Hydra composition) |
| O2 | HIGH | `lm_eval` alignment-tax path has no quantization support for QLoRA models |
| O3 | MEDIUM | Diagnostics use 3 hardcoded prompts; `compute_loss_landscape` imported but unused |
| O4 | HIGH | Recommendation ranking: positive-item extraction bug + tie-breaking bias |
| O5 | HIGH | QLoRA router `requires_grad` toggle may not produce valid gradients for 4-bit weights |
| O6 | BLOCKER | `configs/base_benchmarks.json` must be created before Pareto analysis works |
