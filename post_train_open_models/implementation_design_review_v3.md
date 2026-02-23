# Implementation Design v3 Review

## V2 Issue Resolution Scorecard

All 10 items from the v2 review are addressed. Quality of each fix:

| # | V2 Issue | Status | Quality |
|---|----------|--------|---------|
| 1 | Forward-wrapping vs. gradient checkpointing | **Fixed** | Good. `MoESFTTrainer`/`MoEDPOTrainer` subclasses capture router logits in `compute_loss` — no monkey-patching. Step-gating avoids memory overhead. |
| 2 | DPO VRAM on Qwen3-30B-A3B | **Fixed** | Good. `validate_dpo_vram()` in Phase 0 with `precompute_ref_log_probs=True` fallback. |
| 3 | `ResidualStreamHooks` missing tokenizer | **Fixed** | Good. `capture()` now accepts pre-tokenized inputs. Clean separation of concerns. |
| 4 | PEFT unwrapping depth | **Fixed** | Good. `while hasattr(model, 'base_model')` loop handles arbitrary wrapping depth. |
| 5 | OLMoE DPO missing from Phase 4 | **Fixed** | Good. Added `olmoe_dpo.yaml` sweep and Phase 4 commands. ~5 GPU-hours. |
| 6 | Checkpoint → DPO sweep integration | **Fixed** | Good. `select_best_checkpoint.py` generates per-model Hydra override YAMLs. |
| 7 | `greater_is_better` not set | **Fixed** | Correct. Inferred from metric name. |
| 8 | bf16/fp16 dtype mismatch | **Fixed** | Correct. OLMoE/OLMo now loaded in bf16. |
| 9 | `num_experts` dual source of truth | **Fixed** | Correct. Removed from YAML, read from `model.config` at runtime. |
| 10 | No W&B run grouping | **Fixed** | Correct. `group: "${model.name}_${task.name}"` added. |

---

## Remaining Issues

This is a mature design at this point. No blocking bugs remain. What follows are nits, edge cases, and forward-looking concerns — the kind of things to keep in mind during implementation rather than issues that need design changes.

### 1. `MoEDPOTrainer.compute_loss` super() call may not return outputs correctly

**Severity: Low-Medium**

The `MoEDPOTrainer` does:

```python
result = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
loss, outputs = result if isinstance(result, tuple) else (result, None)
```

TRL's `DPOTrainer.compute_loss` has a different signature and return structure than `SFTTrainer.compute_loss`. In recent TRL versions (0.12+), `DPOTrainer` doesn't override `compute_loss` the same way — the DPO loss computation happens in `get_batch_loss_metrics` or `concatenated_forward`. The `outputs` returned here may not contain `router_logits` because the DPO loss is computed from log-probabilities, not raw model outputs. The router logits would need to be captured from the inner `model(**inputs)` calls that DPO makes internally.

**Recommendation:** During Phase 0 implementation, verify that `outputs.router_logits` is actually populated in the DPO trainer's loss computation. If not, fall back to the simpler approach of logging routing diagnostics only during SFT (where they're most informative anyway — routing collapse during SFT is the primary concern). DPO routing diagnostics are a nice-to-have, not essential.

### 2. `select_best_checkpoint.py` generates top_k=3 for MoE but top_k=1 for dense — asymmetric

**Severity: Low**

The docstring says "For MoE models (top_k=3)" and "For dense models (top_k=1)". But the function signature has a single `top_k=3` parameter, and the asymmetry isn't implemented — it would use top_k=3 for both unless there's model-level branching inside. The proposal says "best 3 SFT configs" for MoE (27 DPO runs) and just "best SFT checkpoint" for dense (9 DPO runs), so the asymmetry is intentional.

**Recommendation:** Either pass different `top_k` per model group, or have the function internally check `is_moe` from the W&B run tags and apply top_k=3 for MoE, top_k=1 for dense.

### 3. OLMoE DPO sweep config references generated adapter paths but doesn't show how

**Severity: Low**

The `olmoe_dpo.yaml` has a comment saying `sft_adapter_path populated by select_best_checkpoint.py → generated YAML`, but the sweep definition doesn't include `sft_adapter_path` in its params. This works if the Phase 3.5 script generates `dpo_olmoe_1b_7b.yaml` and `dpo_olmo_1b.yaml` which override this config — but the execution flow shows both the hand-written `olmoe_dpo.yaml` and the generated `dpo_olmoe_1b_7b.yaml`. It's unclear which one is actually used.

**Recommendation:** Drop the hand-written `olmoe_dpo.yaml` from `configs/sweep/` and rely entirely on the generated YAMLs from `select_best_checkpoint.py`. This eliminates the ambiguity.

### 4. Proposal v2 now says "Phase 5" for Muon but also "Phase 7"

**Severity: Nit**

The proposal has a minor inconsistency: the optimizer section says "Phase 7 extension" but one place in the phased execution list says "Phase 5". The implementation design correctly uses Phase 7 throughout. This is a proposal-side cleanup, not an implementation issue — noting it here for completeness since the user may want to fix it in the proposal.

### 5. Compute budget needs updating for OLMoE DPO addition

**Severity: Low**

Adding OLMoE/OLMo DPO to Phase 4 (~5 GPU-hours, ~36 runs) isn't reflected in the proposal's compute table (§6). The total would go from ~294 to ~299 core A40-hours. Negligible, but the table and wall-clock estimates should stay accurate for SLURM allocation requests.

### 6. No reproducibility seed for DPO pair construction

**Severity: Low**

The `construct_politeness_dpo_pairs` uses `SentenceTransformer("all-MiniLM-L6-v2")` for embedding and then cosine similarity matching. The embedding is deterministic, but the pairing logic (which high-score sentence gets matched to which low-score sentence when multiple candidates exceed the 0.6 threshold) could vary depending on iteration order. The SFT data loading uses `cfg.seed` for shuffling, but the DPO pair construction doesn't show a seed parameter.

**Recommendation:** Pass `cfg.seed` into pair construction and use it for any tie-breaking or random sampling decisions.

---

## Assessment

The design is ready for implementation. The three iterations of review have resolved all blocking bugs (v1: 4 bugs, v2: 1 bug, v3: 0 bugs), all proposal misalignments (v1: 4 gaps, v2: 1 gap, v3: 0 gaps), and all significant design concerns (v1: 4 issues, v2: 5 issues, v3: 0 significant).

The remaining items above are implementation-time verifications (DPO trainer router logit capture), minor config cleanups (duplicate sweep YAML, checkpoint selector asymmetry), and bookkeeping (compute table, reproducibility seed). None require design-level changes.

Recommended implementation order:

1. Phase 0 scripts first (`validate_models.py`, `prepare_data.py`) — these are gating
2. `src/models/` (loader, router_config, lora_targets) — foundation
3. `src/training/callbacks.py` + trainer subclasses — the novel engineering
4. `src/training/sft.py` → run primary comparison → verify W&B logging looks right
5. `src/training/dpo.py` → verify adapter stacking on actual models
6. `src/steering/` → can be developed in parallel with steps 4-5
7. `src/evaluation/` and `src/analysis/` → can be developed in parallel
8. Full sweep execution