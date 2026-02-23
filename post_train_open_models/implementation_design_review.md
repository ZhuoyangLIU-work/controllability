# Implementation Design Review: MoE vs. Dense Post-Training

## Overall Assessment

This is solid engineering work. The Hydra + TRL + PEFT stack is the right choice, the directory structure is clean and modular, the config system is well-designed for the sweep dimensions we need, and the W&B tagging scheme will make analysis tractable. Feedback is organized by severity.

---

## Bugs / Errors

### 1. DPO merge-and-unload on quantized model will fail

**Severity: Blocking**

In `src/training/dpo.py`, the code does:

```python
model = PeftModel.from_pretrained(model, cfg.sft_adapter_path)
model = model.merge_and_unload()  # Merge SFT adapter before applying DPO LoRA
```

You cannot merge LoRA weights into a 4-bit quantized model — `merge_and_unload()` requires the base weights to be in a mergeable dtype (fp16/bf16). For QLoRA models, you'd need to either (a) dequantize first (defeats the memory savings), or (b) skip the merge and instead stack a second LoRA adapter on top of the SFT adapter. TRL's DPOTrainer supports this via the `model_adapter_name` / `ref_adapter_name` pattern where the reference model is the SFT adapter and the policy model adds a DPO adapter on top. This is the standard approach for QLoRA DPO. For the fp16 OLMoE/OLMo pair, merge-and-unload would work fine.

**Fix:** Use TRL's adapter stacking for QLoRA models. Branch on `cfg.quantization` to choose merge-and-unload (fp16) vs. adapter stacking (QLoRA).

### 2. `find_router_params` will match non-router "gate" params

**Severity: Blocking**

The pattern `"gate" in name and "lora" not in name` will match the MLP gating projections (`gate_proj`) in both dense and MoE models, not just MoE router gates. In Qwen3-MoE, the router is likely at `model.layers.*.mlp.gate.weight` (a single linear projection) while each expert has `gate_proj`, `up_proj`, `down_proj`. The filter needs to be more precise — check for `mlp.gate.weight` specifically (not `gate_proj`).

The open item #1 acknowledges this but it should be flagged as a blocking issue, not a "future resolution."

**Fix:** Make `find_router_params` architecture-aware. Add a Phase 0 model inspection script that dumps `model.named_parameters()` and `model.named_modules()` to verify exact router parameter names before any training runs. This resolves open items #1 and #2.

### 3. `RoutingDiagnosticsCallback._capture_routing` hook is on the wrong module

**Severity: High**

The code registers hooks on modules where `self._is_router_module(name, module)` is true and then captures `output` of that module. But the router/gate module is typically a `nn.Linear` whose output is just the raw logits. For Qwen3-MoE, the routing probabilities and top-K selection happen *after* the gate linear layer, inside the MoE block's forward method. The hook captures pre-softmax logits, which is actually fine for entropy computation (apply softmax yourself), but the docstring says "routing weights" which is misleading.

More importantly, you need the *post-top-K* selection pattern (which experts were actually chosen) for the Gini coefficient. The current hook only gets raw logits — you'd need to hook the MoE block itself, not just the gate linear layer, to see which experts were dispatched.

**Fix:** Hook the MoE block (not the gate linear layer) and capture both raw logits (for entropy) and dispatch indices (for Gini). Alternatively, use `model.config.output_router_logits = True` and capture routing info from the model's forward output, which some HF MoE implementations support natively.

### 4. Gradient norm decomposition double-counts `gate_proj`

**Severity: Medium**

In `_compute_gradient_norms`, the condition for expert params checks for `"gate_proj"`, but the router params check is `"gate" in name`. A parameter named `layers.5.mlp.experts.3.gate_proj.weight` would match *both* conditions. The expert match happens second so it'd overwrite, but accumulating norms this way is still wrong.

**Fix:** Use mutually exclusive patterns. Check for `mlp.gate.weight` (router) vs. `gate_proj` (expert MLP gating) explicitly, and add an assertion that no parameter is counted in multiple buckets.

---

## Inconsistencies with Proposal

### 5. No recommendation DPO — correct, but scope it explicitly

The proposal only specifies DPO for politeness (Experiment 3), not for recommendation. The implementation design doesn't include recommendation DPO either, which is correct — but the DPO data module (`src/data/dpo_pairs.py`) should be clearly scoped to politeness only in its docstring/naming to avoid confusion.

### 6. Sentiment sanity check missing from data modules

The proposal's §4.3 specifies 100 sentiment contrastive pairs as a CAA sanity check. There's no `src/data/sentiment_pairs.py` or mention of sentiment in the data preparation.

**Fix:** Add `src/data/sentiment_pairs.py` to the data module. It's small (~100 pairs) but important for validating the steering pipeline independently of politeness.

### 7. Alignment tax evaluation not in the execution flow

The proposal mandates MMLU, ARC, HellaSwag on all post-trained checkpoints. The `src/evaluation/alignment_tax.py` exists in the directory structure but isn't called anywhere in the execution flow section.

**Fix:** Integrate alignment tax eval into `scripts/run_eval.py` and call it after each phase's training completes. Add it to the Phase 1–3 execution flow commands.

### 8. Ranking evaluation not fully specified in `recommendation_eval.py`

The proposal now includes Hit@1, Hit@5, NDCG@10 ranking evaluation, but the data module `src/data/recommendation.py` only mentions "prepare ranking evaluation candidates" in a docstring. The ranking candidate generation (1 positive + 9 negatives per test user) needs explicit implementation.

**Fix:** Add explicit candidate generation logic to `recommendation.py` and ensure `recommendation_eval.py` computes ranking metrics by scoring each candidate with the model's Yes probability.

---

## Design Concerns

### 9. SLURM job packing may not achieve 4× throughput

The sbatch template uses `--gres=gpu:a40:1`. This is correct for Hydra submitit — each config gets its own 1-GPU job — but you need to ensure SLURM allows 4 concurrent jobs on the same node. If the SLURM partition is configured for exclusive node allocation (which is common for multi-GPU nodes), you'd either need `--gres=gpu:a40:4` with a local parallelism wrapper, or confirm the partition supports job packing.

The current design assumes job-level parallelism via SLURM scheduling, which is cleaner but may not achieve 4× throughput if the scheduler doesn't colocate jobs.

**Fix:** Run a quick test with 4 single-GPU jobs on the same node to confirm colocated scheduling works. If not, add a `--nodes=1 --exclusive` + `torchrun`-style local launcher or GNU parallel wrapper.

### 10. Hook cleanup is fragile

`ResidualStreamHooks` registers permanent forward hooks in `__init__`. If the model is used for both training and steering (e.g., evaluating steering on post-SFT checkpoints), these hooks would fire during training too, silently capturing activations and consuming memory.

The `_capture_mode` flag is a step in the right direction but isn't shown being toggled anywhere.

**Fix:** Make hooks context-managed (`__enter__`/`__exit__`) or explicitly gated by a mode flag that's toggled in the public API. Alternatively, register/deregister hooks per operation rather than keeping them permanent.

### 11. No early stopping or checkpoint selection logic

The proposal's DPO phase says "starting from the best SFT checkpoint (selected by validation politeness score)." The implementation has `save_strategy="epoch"` but no logic for selecting the best checkpoint across a sweep.

**Fix:** Add a checkpoint selector script (`scripts/select_best_checkpoint.py`) that queries W&B for best validation metric per config and writes the adapter path for downstream consumption (DPO, steering). This is a critical piece — Phase 4 depends on best SFT output.

### 12. Hydra output directory naming may collide

The output dir pattern `${model.name}_${task.name}_${now:%Y%m%d_%H%M%S}` doesn't include the sweep dimensions (LR, epochs, LoRA target, router config, aux loss). If two jobs from the same sweep launch in the same second, they'd collide.

**Fix:** Use Hydra's built-in `${hydra:job.num}` or include the sweep params in the path (e.g., `${model.name}_${task.name}_lr${training.lr}_ep${training.epochs}_${seed}`).

---

## Good Decisions Worth Affirming

- **TRL over raw HuggingFace Trainer** — correct, saves substantial boilerplate for SFT/DPO.
- **Hydra + submitit** — excellent for this sweep size. Composable configs avoid the combinatorial explosion of shell scripts.
- **LoRA adapters only (~10-50MB)** — keeps storage manageable at ~216 adapters × 50MB ≈ ~10GB per task.
- **Separate from Marin** — right call. No JAX dependency contamination.
- **W&B tagging structure** — well-designed for the analysis phase. The `phase: primary | sweep | extension` tag is particularly useful for filtering runs during analysis.

---

## Recommendations (Priority-Ordered)

1. **Fix the QLoRA DPO merge bug** — use TRL's adapter stacking instead of merge-and-unload. This is a blocking error that will crash DPO training on all Qwen3 runs.
2. **Fix `find_router_params`** — make it architecture-aware with exact parameter name patterns. Add a Phase 0 model inspection script that dumps `model.named_parameters()` and `model.named_modules()` to verify exact router parameter names before any training runs. This resolves open items #1 and #2 from the design doc.
3. **Fix the routing hook to capture post-dispatch expert selection**, not just gate logits. For Gini computation you need to know which experts were actually activated, not just the raw router logits.
4. **Add a checkpoint selector script** (`scripts/select_best_checkpoint.py`) that queries W&B for best validation metric per config and writes the adapter path for downstream consumption (DPO, steering).
5. **Add sentiment pairs** to the data pipeline (`src/data/sentiment_pairs.py`).
6. **Add SLURM job packing verification** — run a quick test with 4 single-GPU jobs on the same node to confirm colocated scheduling works.
7. **Integrate alignment tax eval** into the execution flow — call it after each training phase, not as a standalone.

---

## Note on Open Items

The open items listed at the bottom of the design doc are the right things to worry about, but **#1 (router module naming)** and **#3 (TRL + aux loss integration)** should be resolved in Phase 0, not deferred. They're both potential showstoppers that could waste days of compute if they don't work as expected. Build a Phase 0 validation script that:

1. Loads each model (Qwen3-4B, Qwen3-30B-A3B, Qwen3-8B, OLMoE-1B-7B, OLMo-1B)
2. Prints all parameter names containing "gate" or "router"
3. Runs a single forward pass with `output_router_logits=True` and checks the output format
4. Applies LoRA and verifies the correct modules are targeted
5. Runs 1 training step with aux loss enabled and verifies it appears in the loss

This takes ~30 minutes of GPU time and prevents days of debugging later.