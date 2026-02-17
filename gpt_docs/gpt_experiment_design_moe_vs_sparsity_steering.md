# Experiment Design: Dense vs MoE vs Regularized/Low-Rank “Sparse” LMs and Their Response to Steering

Date: 2026-02-13  
Target environment: Marin stack; 4×A40 GPUs per run; max 24h uninterrupted wall-clock/job; total budget up to ~1e20 training FLOPs.

## 1) Research questions (concrete, testable)

### RQ1 — Systems/efficiency reality on your hardware
How do **throughput, MFU, and stability** compare across:
1) dense Transformers,
2) Switch-style MoE Transformers,
3) “directly-regularized” or structurally constrained alternatives (e.g., low-rank FFN/attention; optional structured sparsity)?

Motivation: Marin’s own MoE-vs-dense report shows MFU penalties can be meaningful and can shift the “better model” boundary in wall-clock time.  
Source: https://github.com/marin-community/marin/issues/1183

### RQ2 — Fine-tunability / steerability per unit base quality
For models matched by **pretraining loss/perplexity** (not just tokens), how much effort is required to steer to a new behavior?

Operationalize “effort” by:
- number of fine-tuning examples to reach a target behavior score,
- fine-tuning steps / wall-clock,
- number of trainable parameters (full FT vs LoRA vs router-only updates),
- and *collateral damage* on general evals.

### RQ3 — Does “modularity” from MoE translate to more controllable updates?
Does MoE enable steering with less interference by selectively updating:
- only the router,
- only a subset of experts,
- or expert adapters,
compared to dense/low-rank models where updates diffuse globally?

## 2) Model families to compare (minimal but informative)

### A) Dense baseline
Standard decoder-only Transformer.

### B) MoE baseline (Switch-style)
Replace some FFN blocks with MoE blocks:
- top-1 or top-2 routing
- router auxiliary loss for load balancing
- capacity factor / token dropping tracked

Core reference: Switch Transformers (JMLR). https://www.jmlr.org/papers/v23/21-0998.html

### C) “Direct” alternatives to MoE
Pick one primary alternative for your first round (to keep scope realistic):

**Option C1 (recommended first): low-rank FFN**
- Replace FFN projections with factorized matrices of rank `r` (explicit low-rank parameterization).
- Optionally add a regularizer that encourages even lower effective rank (surrogate to nuclear norm).
- This is conceptually aligned with “nuclear norm” ideas but avoids per-step SVD costs.  
Motivation sources: LoRA shows low-rank structure is a strong inductive bias for adaptation. https://arxiv.org/abs/2106.09685  
Background on low-rank attention trends: https://www.emergentmind.com/papers/2410.23819

**Option C2 (optional later): structured sparsity (2:4)**
- Apply N:M structured sparsity in selected weight matrices (e.g., FFN) and evaluate whether training + kernels can exploit it.
- Relevant if you want speedups on A40-class GPUs, but engineering effort may be higher.  
Source: NVIDIA Ampere structured sparsity overview. https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/

**Option C3 (researchy/harder): dynamic sparse training (RigL-like)**
- Requires mask updates and sparse-aware kernels; may not yield speedups but is scientifically interesting for representational questions.  
Source: RigL. https://arxiv.org/abs/1911.11134

## 3) Pretraining plan (designed for 24h job limit)

### Key principle: compare at multiple “normalizations”
You want at least two comparison lenses:
1) **Iso-FLOPs / iso-token**: same token count and (for MoE) same active compute.
2) **Iso-wall-clock**: same total training time (e.g., 20 hours).
3) **Iso-quality checkpoints** (preferred for steering comparison): pick checkpoints where validation loss matches.

### Suggested two-stage scaling (keeps risk low)

**Stage 0: Pipeline sanity + measurement**
- 1 dense run at small size, confirm:
  - stable loss curve
  - checkpoint/resume works
  - throughput/MFU logging works
  - eval harness works
- Use Marin’s local GPU tutorial as a template. https://marin.readthedocs.io/en/latest/tutorials/local_gpu.html

**Stage 1: Pilot comparison (small, fast)**
- 3 architectures (Dense, MoE, Low-rank) × 2 seeds
- Single model size (choose the largest that comfortably fits on 4×A40 with your intended seq_len)
- Train each to a modest token budget (enough to see trends; not necessarily “max quality”).

**Stage 2: Confirmatory run (medium)**
- Repeat at a larger size or longer token budget.
- Only after you have stable MoE routing and comparable dense baselines.

### Checkpointing + resubmission
Because you only get 24h uninterrupted:
- set a checkpoint frequency that guarantees at least 1–2 checkpoints per job,
- standardize on resuming via `initialize_from_checkpoint_path`,
- encode `time` limits + GPU requests in SlurmExecutor settings.

Docs:
- Training config: https://marin.readthedocs.io/en/latest/training_config.html  
- Slurm executor: https://marin.readthedocs.io/en/latest/executor/slurm.html

## 4) Steering / fine-tuning interventions to test

To make “response to steering” concrete, test 2 complementary steering paradigms:

### A) Parameter updates (SFT / PEFT)

**Baseline**: LoRA fine-tuning on a small instruction or behavior dataset.  
Source: https://arxiv.org/abs/2106.09685

**MoE-specific variants** (these are the scientifically interesting ones):
1) **Router-only FT**: freeze all experts; fine-tune router to change routing behavior for a target task.
2) **Subset-expert FT**: fine-tune only `k` experts most used by task prompts.
3) **Expert-LoRA**: apply LoRA only to expert FFN weights (and optionally the router).

Use Marin’s default SFT step where possible:
- Default steps docs (includes `default_sft`): https://marin.readthedocs.io/en/latest/executor/steps.html

### B) Activation steering (inference-time)

Use a method like Contrastive Activation Addition (CAA):
- compute a “behavior direction” from contrastive prompt pairs,
- add it to activations at selected layers during generation,
- evaluate behavioral change without overwriting base knowledge.

Source: https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/

Why include this: it tests whether sparsity changes the geometry of representation space and the transferability of directions.

## 5) Steering tasks and evaluation metrics (small-model friendly)

Pick tasks where:
- you can create/obtain small supervised datasets,
- evaluation can be automated (or at least weakly supervised),
- and “steering success” is unambiguous.

Suggested task suite (3–4 tasks total):

1) **Style steering** (e.g., formal vs casual; Shakespeare vs modern)
   - Metric: style classifier score; human spot-checks.

2) **Refusal / safety policy steering**
   - Metric: refusal rate on a curated unsafe prompt set; false refusal on safe prompts.

3) **Domain steering** (e.g., code vs prose; biomedical vs general)
   - Metric: perplexity on domain corpus; task-specific classification accuracy.

4) **Sentiment/toxicity steering**
   - Metric: sentiment classifier; toxicity classifier (be careful about classifier bias).

Always include:
- **retained general capability**: perplexity on a held-out general set, plus a small eval suite.
- **interference**: delta on unrelated behaviors after steering.

## 6) Analysis: what to log and how to interpret

### A) Pretraining metrics
- loss/perplexity vs tokens and vs wall-clock
- throughput (tokens/s), MFU
- stability indicators (grad norm spikes, NaNs)

### B) MoE routing metrics (critical)
- per-expert token counts / load variance
- router entropy
- fraction of dropped tokens (if any)
- routing changes after fine-tuning (distribution shift)

### C) Steering efficiency metrics
- examples-to-target (sample efficiency curve)
- steps-to-target (optimization efficiency)
- trainable-params-to-target (parameter efficiency)
- quality-interference trade-off curve (Pareto)

### D) Activation steering metrics
- effect size vs layer choice and vector magnitude
- generalization across prompt templates
- stability across checkpoints (do directions transfer?)

## 7) Compute budgeting (how to fit in ~1e20 FLOPs)

Use the common dense approximation:
> training FLOPs ≈ 6 × N_active_params × N_tokens

For MoE, treat `N_active_params` as “dense backbone + active expert parameters” (top-1/top-2).

Example pilot budgets (illustrative):
- If `N_active ≈ 200M` and `tokens = 3B` ⇒ FLOPs ≈ 6 × 2e8 × 3e9 = 3.6e18
- 3 architectures × 2 seeds ⇒ ~2.2e19 FLOPs pretraining
- Fine-tuning is typically an order of magnitude smaller than pretraining at these scales.

The point of writing FLOPs down is not perfect accuracy—it’s to ensure you can afford:
- repeats (seeds),
- at least one scale-up stage,
- and enough steering runs to measure variance.

## 8) Biggest risks and mitigations (practical)

1) **MoE runs are unstable or underutilize hardware**
   - Mitigation: start from configs already used in Marin’s MoE experiments; track routing metrics early; reduce expert count; try top-2 routing; tune load-balancing loss.

2) **Comparisons are confounded by different base quality**
   - Mitigation: compare at iso-quality checkpoints (match validation loss), not just iso-tokens.

3) **Steering tasks are too hard for small models**
   - Mitigation: pick tasks where even ~100–500M models can show measurable behavior changes (style/domain/refusal).

4) **Alternative sparsity baseline is too engineering-heavy**
   - Mitigation: begin with low-rank FFN (factorized layers) as the “direct regularization” baseline; defer dynamic sparse training to a follow-up.

