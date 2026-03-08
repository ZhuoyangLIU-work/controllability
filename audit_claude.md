# Post-Train Module Audit

Audit date: 2026-03-06
Scope: `post_train_open_models/src/`, `tests/`, `scripts/`, `configs/`

---

## Summary

The codebase is well-structured with clear separation of concerns. However, I found **5 bugs**, **5 significant issues**, and several minor concerns. The test suite has meaningful coverage for core logic but gaps in data loading and integration testing. One test is a tautology that provides no real assurance.

---

## Bugs (will cause incorrect behavior)

### BUG-1: Inconsistent Intel Polite Guard label casing across modules
**Severity: HIGH** — will cause empty datasets for DPO and steering

| File | Line | Label values used |
|------|------|-------------------|
| `src/data/politeness.py` | 22, 59 | `"polite"`, `"somewhat polite"`, `"impolite"` (lowercase) |
| `src/data/dpo_pairs.py` | 95-96 | `"Polite"`, `"Impolite"` (capitalized) |
| `src/data/steering_pairs.py` | 86-87 | `"Polite"`, `"Impolite"` (capitalized) |

Only one casing can be correct for the Intel Polite Guard dataset. If the dataset uses lowercase labels, then `dpo_pairs.py` and `steering_pairs.py` will filter to 0 examples, silently producing empty DPO pair sets and empty steering augmentation. If capitalized, then `politeness.py` SFT data loading breaks.

### BUG-2: `gradient_norms.py` misclassifies Mixtral/Marin expert FFN params
**Severity: MEDIUM** — incorrect gradient norm decomposition for Marin models

`src/diagnostics/gradient_norms.py:27-29` checks for `"up_proj"`, `"down_proj"`, `"gate_proj"` but **does not** check for Mixtral/Marin naming: `w1`, `w2`, `w3`. These params fall into the "other" bucket instead of "expert".

Meanwhile, `src/training/callbacks.py:114` has the correct implementation that includes `".w1.", ".w2.", ".w3."`. The two implementations are inconsistent — the standalone diagnostics module is wrong for Mixtral/Marin models.

### BUG-3: Politeness SFT data formatting creates an echo task
**Severity: MEDIUM** — model trains on wrong signal

`src/data/politeness.py:46-49`:
```python
ds = ds.map(
    lambda x: {
        "text": f"{POLITENESS_PROMPT_TEMPLATE.format(context=x['text'])}\n\n{x['text']}"
    }
)
```

This produces: `"Respond politely to the following: [polite sentence]\n\n[same polite sentence]"`. The prompt context and the response body are the **same text**. The model learns to echo the input rather than learning to generate polite responses to arbitrary inputs. The template should use a separate context/question field or pair a question with the polite response.

### BUG-4: `validate_models.py` tests a different checkpoint than configs use
**Severity: LOW** — validation doesn't test the actual training checkpoint

`scripts/validate_models.py:29` validates checkpoint `dense_300m__src-3007ef__step-4000`, but `configs/model/marin_dense_300m.yaml` points to `dense_300m__src-3007ef__step-7629`. The validator approves a checkpoint that won't be used in training. Also, 150m variants are not tested at all.

### BUG-5: `sft_adapter_path` not defined in default config
**Severity: LOW** — DPO training will crash without manual override

`scripts/train_dpo.py` (via `src/training/dpo.py:48`) accesses `cfg.sft_adapter_path`, but `configs/config.yaml` has no default for this field. Running DPO without a Hydra command-line override will raise `AttributeError`. This is by design (DPO depends on prior SFT output), but there's no config-level guard or helpful error message.

---

## Significant Issues (may cause problems or produce misleading results)

### ISSUE-1: `model.print_trainable_parameters()` returns None in log message
**File**: `src/models/loader.py:59`

`model.print_trainable_parameters()` prints to stdout and returns `None`. The f-string `f"trainable params: {model.print_trainable_parameters()}"` will log `trainable params: None` while the actual info goes to stdout, potentially getting lost in SLURM logs.

### ISSUE-2: Response extraction via string slicing is fragile
**Files**: `src/evaluation/recommendation_eval.py:35-36`, `src/evaluation/recommendation_eval.py:76`

`response[len(prompt):]` assumes the decoded output starts with exactly the raw prompt string. Tokenization roundtrips can alter whitespace or add special tokens, causing the slice to include prompt fragments or miss the start of the generation. A more robust approach would be to decode only the newly generated token IDs.

### ISSUE-3: Polite Guard class index assumption is unverified
**File**: `src/evaluation/politeness_eval.py:47`

`probs[:, 1]` assumes class index 1 = "Polite" with only a comment saying "Assume class 1 = 'Polite'". If the model's label mapping is reversed, all politeness scores would be inverted (measuring impoliteness instead).

### ISSUE-4: `run_eval.py` uses hardcoded relative path for recommendation test data
**File**: `scripts/run_eval.py`

Uses `os.path.join("data", "recommendation_test")` — a relative path that depends on working directory. Will fail if the script is run from a different directory or if `prepare_data.py` hasn't been run first. No error message explains this dependency.

### ISSUE-5: `run_analysis.py` expects `eval/mmlu` metric that nothing produces
**File**: `scripts/run_analysis.py`

References `result["summary"].get("eval/mmlu")` for Pareto analysis, but neither SFT nor DPO training logs this metric. The alignment tax formula `max(0, 0.5 - mmlu)` will silently produce `None` or incorrect values, making Pareto plots misleading.

---

## Minor Issues

### `expert_steering.py:148-153` — In-place tensor modification in hook
`logits = output` is an alias, not a copy. The `+=` and `-=` operations modify the original output tensor in-place. While this works under `torch.no_grad()`, it's fragile — should use `output.clone()` first.

### `statistics.py:36-37` — Cohen's d uses population std
`a.std()` defaults to `ddof=0` (population std). Standard Cohen's d uses `ddof=1` (sample std). With small N this could meaningfully affect effect size estimates.

### `diagnostics/loss_landscape.py:7` — Unused import
`import copy` is imported but never used.

### `callbacks.py:30-35` and `diagnostics/expert_utilization.py:11-16` — Duplicated `compute_gini`
The exact same function is implemented in two places. Should be imported from one canonical location.

### `politeness_eval.py:83-87` — ConvoKit import is wasted
`compute_convokit_strategies` imports `TextParser` from `convokit` but never uses it — the function uses simple keyword matching instead. The import adds a dependency that isn't utilized.

### `config.yaml:17` — `model.arch` field used for W&B tags
Config references `${model.arch}` but this is just `"dense"` or `"moe"` — same information as `${model.is_moe}`. Works fine, just redundant.

---

## Test Audit

### `test_router_config.py` — GOOD with one weak test
- **11 tests**, all valid and meaningful
- Covers Qwen3/OLMoE and Mixtral naming conventions
- Tests suffix matching, gate_proj exclusion, all three router strategies
- **Weak test**: `test_find_router_params_excludes_lora` (line 100-111) never adds LoRA params to the model. It asserts existing non-LoRA params don't contain "lora" — a tautology. Should create a model with simulated LoRA param names to actually test the exclusion logic.

### `test_lora_targets.py` — GOOD
- **8 tests**, all valid and thorough
- Covers all branches: `attention_only`, `attention_mlp`, Mixtral family, unknown target
- Minor style: `test_resolve_unknown_raises` uses try/except instead of `pytest.raises`

### `test_data_loading.py` — WEAK
- **4 tests**, only 2 test real logic
- Only tests `load_sentiment_steering_pairs()` (static hardcoded data — trivially correct)
- `test_dpo_pair_seed_reproducibility` tests Python's `random.Random`, not the actual DPO pair construction. It passes trivially and provides zero assurance about the actual code.
- **Missing coverage**: No tests for `load_politeness_sft_data`, `load_politeness_dpo_data`, `load_recommendation_sft_data`, or the data formatting in `load_intel_polite_guard`

### `test_steering_hooks.py` — GOOD
- **7 tests**, all valid
- Tests PEFT unwrapping (single and double), capture mode, injection mode, cleanup
- Good edge case: tests that capture state is reset outside context manager
- Good integration: tests that injection modifies downstream layer outputs

---

## Config Consistency

### Config structure is sound
- 5-group composition (model, task, lora, router, training) works correctly
- LoRA hyperparams (r, alpha, dropout) are in model configs; LoRA target choice is a separate config group — this split is intentional and correct
- `loader.py:38-41` reads `mcfg.lora.r` (model-specific) and `cfg.lora.target` (config group) consistently

### Config coverage
- All 9 model configs have matching fields (name, model_id, model_family, arch, is_moe, quantization, lora)
- Task configs have appropriate fields for their type
- Training configs properly inherit from default via `defaults: [default]`

### Missing config field
- `training/dpo.yaml` has `dpo_beta` but `training/default.yaml` does not define it — this is fine since DPO inherits from default and adds it

---

## Scripts Audit

### `validate_models.py`
- Tests 7 models but **not** the 150m Marin variants (only tests dense_300m and moe_300m)
- Checkpoint path for dense_300m differs from training config (BUG-4 above)
- DPO VRAM test only covers QLoRA models (Qwen3) — correct since bf16 models merge adapters

### `train_sft.py` and `train_dpo.py`
- Thin wrappers that import from `src/training/sft.py` and `src/training/dpo.py` respectively (via Hydra `@hydra.main`)

---

## Architecture Observations

### Well-designed patterns
1. Router param detection via exact suffix matching is robust — correctly distinguishes `.mlp.gate.weight` (router) from `.gate_proj.weight` (expert FFN)
2. PEFT unwrapping in `hooks.py` via `while hasattr(model, "base_model")` handles arbitrary nesting depth
3. Separation of MoE-specific logic (MoESFTTrainer, RoutingDiagnosticsCallback) from standard training is clean
4. Step-gating of router logit capture (`_should_capture`) is a good memory optimization

### Potential concerns for research validity
1. **BUG-3** (echo task formatting) means any SFT training done so far may not have trained what was intended
2. **BUG-1** (label casing) means DPO pairs and steering augmentation may have been empty
3. If both BUG-1 and BUG-3 are present in the same run, the entire alignment pipeline (SFT -> DPO -> eval) could produce meaningless results

---

## Recommendations (prioritized)

1. **Fix BUG-1 immediately**: Check actual Intel Polite Guard label values and standardize across all modules
2. **Fix BUG-3**: Redesign politeness SFT data formatting with separate context/response fields
3. **Fix BUG-2**: Add `".w1.", ".w2.", ".w3."` to `gradient_norms.py` or import from callbacks
4. **Fix BUG-4**: Sync `validate_models.py` checkpoint paths with configs, add 150m models
5. **Strengthen tests**: Add tests for data loading functions with mocked datasets, replace tautological LoRA exclusion test
6. **Fix ISSUE-2**: Extract generated text by decoding only new token IDs instead of string slicing
