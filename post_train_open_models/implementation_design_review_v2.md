# Implementation Design v2 Review

## V1 Issue Resolution Scorecard

All 12 items from the v1 review are addressed. Quality of each fix:

| # | V1 Issue | Status | Quality |
|---|----------|--------|---------|
| 1 | DPO merge-and-unload on QLoRA | **Fixed** | Correct. Adapter stacking for QLoRA, merge-and-unload for fp16. TRL's `model_adapter_name`/`ref_adapter_name` is the right pattern. |
| 2 | `find_router_params` matching gate_proj | **Fixed** | Correct. Exact suffix `.mlp.gate.weight` with assertion on count. |
| 3 | Routing hook on wrong module | **Fixed** | Correct. Uses `output_router_logits=True` model output instead of gate hooks. |
| 4 | Gradient norm double-counting | **Fixed** | Correct. Mutually exclusive patterns with `name.endswith(ROUTER_PARAM_SUFFIX)` checked first. |
| 5 | DPO scoped to politeness | **Fixed** | Docstring updated, function renamed to `construct_politeness_dpo_pairs`. |
| 6 | Missing sentiment pairs | **Fixed** | `src/data/sentiment_pairs.py` added. Included in Phase 5 execution flow. |
| 7 | Alignment tax not in execution flow | **Fixed** | `run_eval.py --eval_type=alignment_tax` called after each phase. |
| 8 | Ranking eval not specified | **Fixed** | `prepare_ranking_candidates()` added to `recommendation.py`. |
| 9 | SLURM job packing | **Fixed** | Phase 0 includes a 4-job colocate test. GNU parallel fallback provided. |
| 10 | Fragile hook cleanup | **Fixed** | Context managers (`capture_mode()`, `injection_mode()`). |
| 11 | No checkpoint selection | **Fixed** | `scripts/select_best_checkpoint.py` queries W&B, outputs JSON mapping. |
| 12 | Output dir collisions | **Fixed** | Dir now includes `lr`, `epochs`, `lora.name`, `router.name`, `aux_loss_coef`, `seed`. |

All 4 open items from v1 are also resolved via the model architecture inspection section. The router param names, OLMoE layer structure, TRL aux loss integration, and sentence-transformer choice are all documented.

---

## New Issues in V2

### 1. `RoutingDiagnosticsCallback` forward-wrapping conflicts with gradient checkpointing

**Severity: Medium-High**

The callback does `model.forward = hooked_forward` to intercept `router_logits` from the output. This monkey-patches the model's forward method. Gradient checkpointing (enabled in `SFTConfig`) also wraps forward methods internally. The interaction between these two wrappings is fragile — gradient checkpointing's recomputation passes may or may not trigger the hooked forward depending on whether PyTorch's checkpoint mechanism calls the original or wrapped forward.

More importantly, storing `self._last_router_logits` as detached tensors on every forward call adds memory overhead proportional to `num_layers × batch × seq_len × num_experts`. For Qwen3-MoE (48 layers, 128 experts), that's 48 tensors of shape `[batch*seq_len, 128]` per step. With batch=4, seq_len=2048, that's ~48 × 8192 × 128 × 4 bytes ≈ 192MB per step stored in Python. Not catastrophic, but unnecessary on non-logging steps.

**Fix:** Only capture on logging steps. Add a `self._should_capture` flag that's set True in `on_step_begin` when `step % log_every == 0` and False otherwise. The hooked forward checks this flag before storing tensors. Alternatively, use TRL's built-in `output_router_logits` support — TRL 0.12+ logs `aux_loss` automatically, and you can access `router_logits` from the trainer's `compute_loss` output by subclassing.

### 2. DPO adapter stacking: reference model shares base weights

**Severity: Medium**

The QLoRA DPO code loads the SFT adapter as `adapter_name="sft"`, then adds a `"dpo"` adapter and sets it active. TRL's DPOTrainer with `ref_adapter_name="sft"` will switch to the SFT adapter for reference model logits. This is correct in principle, but there's a subtlety: both adapters share the same quantized base model and the same forward pass infrastructure. During DPO training, the gradient flows through the "dpo" adapter only, but the reference forward pass (with "sft" adapter) still consumes VRAM for the KV cache. On the Qwen3-30B-A3B model (already at 33GB), the additional KV cache for reference logits may push past the 48GB A40 limit.

**Fix:** Verify VRAM fits by running 1 DPO step on Qwen3-30B-A3B in `scripts/validate_models.py`. If it doesn't fit, use `ref_model=None` with `precompute_ref_log_probs=True` in DPOConfig — this precomputes reference logits in a separate pass before training, avoiding the double KV cache. Add this to the Phase 0 validation script.

### 3. `ResidualStreamHooks` missing `self.tokenizer`

**Severity: Bug**

The `capture()` method calls `self.tokenizer(prompt, ...)` but `__init__` only takes `model` — no tokenizer is passed or stored. This will raise `AttributeError` at runtime.

**Fix:** Either pass tokenizer to `__init__` and store it, or change `capture()` to accept pre-tokenized inputs (`input_ids` tensor) and have the caller handle tokenization. The latter is cleaner since `CAASteeringEngine` already has access to the tokenizer.

### 4. `_get_decoder_layers` PEFT model traversal may be wrong

**Severity: Medium**

The code tries `base.model.model.layers` for PEFT-wrapped models. But PEFT wrapping depth depends on the model type: for `PeftModelForCausalLM`, the hierarchy is typically `peft_model.base_model.model.model.layers` (PeftModel → PeftModelBase → base model → inner model → layers). The code checks `hasattr(base, 'base_model')` and unwraps one level, but then checks `base.model.model.layers` which adds two more `.model` levels. This may or may not work depending on whether the model is single-adapter, multi-adapter (DPO stacking), or merged.

**Fix:** Use PEFT's utility: `from peft import get_peft_model_state_dict` isn't right here, but you can do `model.get_base_model()` to get the unwrapped model, then access `.model.layers`. Or just be explicit:

```python
def _get_decoder_layers(self):
    model = self.model
    while hasattr(model, 'base_model'):
        model = model.base_model
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    raise ValueError(...)
```

### 5. No OLMoE DPO in execution flow

**Severity: Low-Medium**

The Phase 4 DPO commands only run on `qwen3_4b,qwen3_30b_a3b`. The proposal's DPO section (Experiment 3) doesn't explicitly exclude OLMoE/OLMo from DPO, and testing DPO on the fp16 pair would strengthen the quantization confound analysis (RQ5) — if DPO instability only appears on Qwen3-MoE (QLoRA) but not OLMoE (fp16), that's informative. OLMoE DPO is cheap (fp16, small model, 9 + 27 = 36 runs at ~8 min each ≈ 5 GPU-hours).

**Fix:** Add OLMoE/OLMo DPO to Phase 4 execution commands. This fits within the existing compute budget.

### 6. `select_best_checkpoint.py` doesn't handle the MoE "best 3 configs" selection for DPO

**Severity: Medium**

The proposal says DPO uses "best 3 SFT configs" for MoE (yielding 3 β × 3 configs × 3 seeds = 27 runs). The checkpoint selector returns `top_k=3` configs per group, but the DPO execution command uses a single `sft_adapter_path=<from best_sft_checkpoints.json>`. The Hydra sweep for DPO needs to iterate over 3 adapter paths per model, not just 1. The current execution flow doesn't show how to pass multiple adapter paths through Hydra's multirun.

**Fix:** Have `select_best_checkpoint.py` output a Hydra override file (e.g., `sft_adapter_path=path1,path2,path3`) that can be included in the DPO sweep config. Or generate a DPO-specific sweep YAML with the adapter paths hard-coded.

---

## Minor Issues

### 7. `load_best_model_at_end=True` without `greater_is_better`

The SFT trainer config sets `load_best_model_at_end=True` and `metric_for_best_model=cfg.task.primary_metric`. If the primary metric is `eval_loss` (lower is better), this works by default. But if it's `eval/politeness_score` (higher is better), you need `greater_is_better=True` explicitly.

### 8. `bf16=True` for OLMoE/OLMo loaded in fp16

The SFT trainer config uses `bf16=True` globally. OLMoE/OLMo are loaded in `torch.float16`. Mixed precision training with bf16 compute on fp16 weights works on A40s (Ampere architecture supports both), but this is a dtype mismatch that could cause subtle numerical differences. Consider loading OLMoE/OLMo in bf16 as well for consistency, or set `fp16=True` when `cfg.model.quantization == "none"`.

### 9. `num_experts` and `num_experts_per_tok` hardcoded in model configs

The model YAML configs hardcode `num_experts: 128` and `num_experts_per_tok: 8` for Qwen3, and `64`/`8` for OLMoE. These should be read from `model.config` after loading to avoid drift if model configs change. The `RoutingDiagnosticsCallback` constructor takes these as params from the model config, which is correct — but the YAML also has them, creating two sources of truth.

### 10. No `wandb.finish()` or run grouping

Each Hydra multirun job creates a separate W&B run. With 216+ MoE runs, the W&B project will be hard to navigate without grouping. Consider setting `wandb.group` in the config (e.g., `group: "${model.name}_${task.name}"`) so that related runs are visually grouped in the W&B dashboard.

---

## Good Additions in V2

- **Model architecture inspection section** — Documenting exact parameter names, shapes, and aux loss integration removes ambiguity. The `validate_models.py` script is the right way to gate Phase 1.
- **Context-managed hooks** — `capture_mode()` and `injection_mode()` are clean and prevent the memory leak concern from v1.
- **DPO adapter stacking** — Correct approach for QLoRA. The branching on `cfg.model.quantization` is the right design.
- **Phase 0 SLURM verification** — Simple 4-job colocate test with GNU parallel fallback.
- **`select_best_checkpoint.py`** — Critical missing piece from v1, now properly bridging SFT → DPO.
- **Explicit `remove_hooks()` method** — Good for cleanup in long-running processes.

---

## Summary of Required Fixes (Priority Order)

1. **`ResidualStreamHooks` missing tokenizer** — Bug, will crash at runtime. Pass tokenizer or accept pre-tokenized inputs.
2. **Forward-wrapping vs. gradient checkpointing** — Add step-gating to avoid capturing on every forward pass. Consider subclassing TRL's trainer instead.
3. **DPO VRAM validation** — Add QLoRA DPO step to `validate_models.py` for Qwen3-30B-A3B. Add `precompute_ref_log_probs=True` fallback.
4. **PEFT model unwrapping** — Use a `while hasattr(model, 'base_model')` loop instead of fixed-depth traversal.
5. **Checkpoint selector → DPO sweep integration** — Output a Hydra-consumable format for the 3 best adapter paths per model.
6. **Add OLMoE/OLMo DPO to Phase 4** — Low cost, strengthens RQ5.
7. **Minor: `greater_is_better`, bf16/fp16 consistency, W&B grouping** — Small fixes, low risk.