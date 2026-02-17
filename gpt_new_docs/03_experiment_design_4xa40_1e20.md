# Experiment Design Spec (4xA40, 24h Jobs, ~1e20 FLOPs)

Date: 2026-02-13  
Status: proposed execution spec for Marin infrastructure

## 1) Constraints and Planning Assumptions

- Hardware per run: **4x NVIDIA A40**
- Runtime cap per scheduler submission: **24h uninterrupted**
- Campaign target: **~1e20 total training FLOPs**
- Training runs must be checkpoint-resumable between jobs.

Independent throughput estimate (to be replaced by pilot measurements):
- If effective sustained training throughput is ~90-210 TFLOP/s aggregate across 4 GPUs, each 24h block delivers roughly ~`7.8e18` to `1.81e19` FLOPs.
- For the planned `~9.96e19` campaign budget, that is ~`5.5-12.8` full-day 4-GPU blocks of raw training compute (practically ~`6-13` with checkpoint/requeue overhead and occasional reruns).

### FLOP accounting

Use dense-transformer approximation:

`C ~= 6 * N_active_params * N_tokens`

For MoE, use active params per token (not total installed params), then track additional systems overhead separately via wall-clock metrics.

## 2) Fairness-Aware Architecture Matrix

We run two explicit fairness groups from day one:

- **Group 1 (iso-active-FLOP):** primary pretraining matrix, matched active params and token budgets.
- **Group 2 (iso-wall-clock):** explicit checkpoint-matched comparisons at equal elapsed training time using Group 1 runs.

| Group | Scope | Match Rule | Additional Pretraining Runs |
|---|---|---|---:|
| Group 1 | Dense vs MoE vs Sparse-Reg at 150M and 300M | same active params + same token budget | 12 |
| Group 2 | Dense vs MoE vs Sparse-Reg time-normalized analysis | same elapsed wall-clock checkpoints (`t={2h,4h,8h,16h,24h}`) | 0 |

### 2.1 Dense baselines (from Marin code templates)

| Model | Layers | d_model | d_ff | n_heads | n_kv_heads | Seq | Vocab |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-150M-template | 6 | 512 | 1792 | 8 | 8 | 4096 | 130k |
| Dense-300M-template | 12 | 768 | 2688 | 12 | 12 | 4096 | 130k |

Rationale: matches Marin preset practice (`150m -> llama_150m` geometry and `300m -> llama_300m`) with `max_seq_len=4096`.

### 2.2 MoE variants (Group 1: iso-active compute oriented)

Matching rule (implemented):
- Dense GLU FFN params/compute per layer scale with `3 * d_model * d_ff_dense`.
- MoE active FFN params/compute per token scale with `3 * d_model * (top_k * d_ff_expert)`.
- To match active FFN with dense: set `d_ff_expert = d_ff_dense / top_k`.

With `top_k=2`:
- 150m tier: `d_ff_dense=1792 -> d_ff_expert=896` and `top_k * d_ff_expert = 1792`.
- 300m tier: `d_ff_dense=2688 -> d_ff_expert=1344` and `top_k * d_ff_expert = 2688`.

| Model | Shared backbone | Experts | Top-k | Expert d_ff (`d_ff_dense / top_k`) | Active FFN width (`top_k * expert_d_ff`) |
|---|---|---:|---:|---:|---:|
| MoE-150M-active | Dense-150M-template attention/embeddings | 8 | 2 | 896 | 1792 (matches dense-150m) |
| MoE-300M-active | Dense-300M-template attention/embeddings | 8 | 2 | 1344 | 2688 (matches dense-300m) |

Capacity note:
- Installed MoE FFN bank per layer is `n_experts * d_ff_expert`; active FFN per token is `top_k * d_ff_expert`.
- Here `n_experts/top_k = 8/2 = 4`, so FFN bank capacity is 4x active FFN while active compute is dense-matched.

Recommended router defaults:
- load-balancing aux loss: `0.01` (or `None` as an ablation)
- capacity factor: `1.25`
- router z-loss: sweep `0.0` and `1e-3` (phase-dependent effects in Marin reports)

### 2.3 Sparse-Reg variants (direct regularization, no routing)

Base architecture equals dense; add one regularization mechanism:

Primary option (recommended): **Jacobian nuclear-norm-inspired regularization** on FFN blocks.

Regularization term:
- `L_total = L_lm + lambda_nn * R_nn`
- `R_nn` = tractable surrogate of FFN Jacobian nuclear norm (per NeurIPS 2024 idea), computed periodically.

Starter sweep:
- `lambda_nn in {1e-4, 3e-4, 1e-3}`
- `apply_every_k_steps in {8, 16}`
- subset layers for compute control: every 4th layer in pilot; all layers only if stable.

Fallback if too expensive:
- neuron-group lasso / magnitude regularization with matched compute budget.

## 3) Pretraining Hyperparameters

These are scaled from Marin retrospectives and small-model issue experience, adjusted for 4xA40 memory/throughput.

| Hyperparameter | Dense | MoE | Sparse-Reg |
|---|---|---|---|
| Optimizer | AdamW | AdamW | AdamW |
| betas | (0.9, 0.95) | (0.9, 0.95) | (0.9, 0.95) |
| eps | 1e-8 default; run 150M pilot check at 1e-15 | 1e-8 | 1e-8 |
| weight decay | 0.1 | 0.1 | 0.1 |
| grad clip | 1.0 | 1.0 | 1.0 |
| LR schedule | warmup-stable-decay (WSDS) | WSDS | WSDS |
| peak LR (150M/300M) | 3e-4 / 2.5e-4 | 3e-4 / 2.5e-4 | 3e-4 / 2.5e-4 |
| min LR factor | 0.1x peak | 0.1x peak | 0.1x peak |
| precision | bf16 mixed precision | bf16 mixed precision | bf16 mixed precision |
| seq length | 4096 | 4096 | 4096 |
| microbatch per GPU | 1 sequence | 1 sequence | 1 sequence |
| grad accumulation | tune to target global batch tokens | tune to target global batch tokens | tune to target global batch tokens |

Global batch target (token-level):
- 150M and 300M tiers: ~`524k` tokens/step (128 seq x 4096), matching Marin small-scale sweep conventions.

## 4) Data Recipe

Use Marin tokenizer/data pipeline and retain mixture-family consistency with 8B/32B retrospectives:
- C4
- CommonCrawl-derived web data
- Dolma/FineWeb components
- peS2o/science
- Stack / The-Stack components

Prescription:
- Keep one fixed mixture for all architecture families in the first campaign.
- Do not co-vary data and architecture in the same matrix.

### Code paths to implement against

- `experiments/defaults.py` (`default_train`, `default_sft`)
- `experiments/simple_train_config.py`
- `experiments/simple_sft_config.py`
- `experiments/speedrun/custom_mixtral.py`
- `experiments/llama.py`
- `lib/marin/src/marin/run/slurm_run.py`

## 5) Campaign Budgeting to ~1e20 FLOPs

## 5.1 Per-run target budgets

- 150M runs: `N_tokens = 6B`  
  `C ~= 6 * 150M * 6B = 5.4e18`

- 300M runs: `N_tokens = 4B`  
  `C ~= 6 * 300M * 4B = 7.2e18`

## 5.2 Group 1 pretraining matrix (iso-active-FLOP)

`3 architectures x 2 scales x 2 seeds = 12 pretraining runs`

Approx pretraining FLOPs:
- 150M block: `3 * 2 * 5.4e18 = 3.24e19`
- 300M block: `3 * 2 * 7.2e18 = 4.32e19`
- subtotal: `7.56e19`

## 5.3 Group 2 fairness analysis (iso-wall-clock)

- No additional pretraining runs.
- Compare checkpoints at matched elapsed wall-clock (`t={2h,4h,8h,16h,24h}`) across all Group 1 runs.
- Additional FLOPs are evaluation-only overhead (included in adaptation/eval budget below).

## 5.4 Pilot + adaptation budgets

- Pilot (stability + throughput + reg sweep): ~`1.2e19`
- Fine-tuning + steering + eval passes: ~`1.2e19`

Grand total: ~`9.96e19` (within 1e20 target)

## 5.5 Wall-time conversion (updated for 150M/300M budgets)

Conversion rule:
- `wall_time_hours ~= FLOPs / (effective_throughput_TF_per_s * 1e12 * 3600)`

Using throughput bracket `90-210 TF/s` over 4xA40:

| Unit | FLOPs | Wall time @90 TF/s | Wall time @210 TF/s |
|---|---:|---:|---:|
| One 150M run (`6B` tokens) | `5.4e18` | `16.7h` | `7.1h` |
| One 300M run (`4B` tokens) | `7.2e18` | `22.2h` | `9.5h` |
| Group 1 subtotal (12 runs) | `7.56e19` | `233.3h` | `100.0h` |
| Pilot + adaptation subtotal | `2.4e19` | `74.1h` | `31.7h` |
| Full campaign total | `9.96e19` | `307.4h` | `131.7h` |

24h job-block equivalent for full campaign:
- compute-only: ~`5.5-12.8` blocks,
- planning envelope: ~`6-13` blocks after checkpoint/resubmission and normal overhead.

## 6) 24h Job Scheduling Template

Per run:
1. set checkpoint interval to 60-90 minutes,
2. reserve final 20-30 minutes of each job for safe checkpoint flush,
3. auto-resubmit until token budget reached.

Use Marin executor/training config fields for resume path management:
- `checkpoint_path`
- `initialize_from_checkpoint_path`

## 7) Fine-Tuning Study

Evaluate three adaptation modes for each pretrained checkpoint:

1. **Full SFT**
2. **LoRA SFT**
3. **Architecture-aware SFT**
   - MoE: router-only and subset-expert update
   - Sparse-Reg: FFN-only update variant

### Suggested SFT defaults

| Setting | Full SFT | LoRA | MoE router-only |
|---|---|---|---|
| LR | 2e-5 | 2e-4 | 5e-4 |
| Batch tokens/step | ~128k | ~128k | ~128k |
| Max steps | 2k-4k | 2k-4k | 2k-4k |
| WD | 0.01 | 0.0 | 0.0 |
| LoRA rank/alpha | N/A | 16 / 32 | optional 8 / 16 on router MLP |

Tasks:
- one safety/refusal set,
- one style/politeness set,
- one domain adaptation set (e.g., code vs general).

## 8) Inference-Time Steering Study

Use CAA-style activation steering for all architectures, plus an MoE-specific expert gating condition.

Protocol:
1. build contrastive prompt pairs per behavior (>=64 pairs/behavior),
2. extract layerwise steering vectors on held-out prompts,
3. choose layer by validation transfer score,
4. sweep steering coefficient `alpha in {-3,-2,-1,0,1,2,3}`.

Report:
- behavior shift score,
- perplexity/quality regression,
- shift-per-alpha efficiency,
- run-to-run variance.

For MoE additionally:
- compare residual steering vs expert deactivation steering.

## 9) Evaluation Metrics and Statistical Plan

Primary metrics:
- pretraining validation PPL,
- adaptation sample efficiency (examples-to-target),
- adaptation compute efficiency (steps-to-target),
- steering efficiency (behavior delta per |alpha|),
- collateral damage (general PPL delta + unrelated benchmark delta).

Statistical plan:
- minimum 2 seeds for full matrix,
- bootstrap CIs on prompt-level metrics,
- paired comparisons at matched validation-PPL checkpoints.

## 10) Stage Gates (Stop/Go)

Gate A (pilot):
- no persistent NaNs,
- stable router load (MoE),
- checkpoint/resume reliability.

Gate B (scale-up):
- each architecture reaches comparable validation-PPL trend at target token budget.

Gate C (full matrix):
- adaptation/steering signals exceed noise floor on at least one behavior task.

If a gate fails:
- reduce matrix width (drop 300M or drop one behavior task) before adding seeds.

## 11) Prescriptions for Marin-Facing Output

1. Publish results with both iso-active-FLOP and iso-wall-clock plots.
2. Include routing telemetry plots in every MoE report.
3. Include one negative result section explicitly (what failed, why, what changed).
4. Preserve exact config fingerprints and checkpoint lineage in issue threads.

## Source Anchors

- [Marin issue #1183](https://github.com/marin-community/marin/issues/1183)  
- [Marin issue #1290](https://github.com/marin-community/marin/issues/1290)  
- [Marin issue #764](https://github.com/marin-community/marin/issues/764)  
- [Marin issue #935](https://github.com/marin-community/marin/issues/935)  
- [Marin issue #524](https://github.com/marin-community/marin/issues/524)  
- [Marin 8B retrospective](https://marin.community/reports/marin-8b-retrospective/)  
- [Marin 32B retrospective](https://marin.community/reports/marin-32b-retrospective/)  
- [Marin docs](https://marin.readthedocs.io/en/latest/)  
- [ESFT (ACL)](https://aclanthology.org/2024.findings-emnlp.278/)  
- [DES-MoE](https://arxiv.org/abs/2502.20380)  
- [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html)  
- [CAA](https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/)  
- [Jacobian nuclear-norm regularization](https://openreview.net/forum?id=3Yw2RrG7js)  
- [L0 regularization](https://arxiv.org/abs/1712.01312)
