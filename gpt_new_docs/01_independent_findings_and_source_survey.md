# Independent Findings and Source Survey

Date: 2026-02-13  
Scope: MoE alignment/fine-tuning difficulty, direct sparsity alternatives (including nuclear-norm-style regularization), and Marin infra/issues relevant to a 4xA40 campaign.

## Executive Findings

1. **The claim that MoEs are harder to adapt/alignment-tune after pretraining is credible and significant, not anecdotal.**  
   Across recent MoE adaptation papers, recurring failure modes include expert specialization drift, catastrophic forgetting during continued fine-tuning, and routing fragility.

2. **The difficulty is conditional, not absolute.**  
   MoE-specific design choices (router losses, capacity, expert update policy) materially affect outcomes; MoEs can still win on quality-per-active-FLOP when trained/tuned carefully.

3. **Direct sparsity/regularization alternatives remove router pathologies but introduce different adaptation risks.**  
   Methods such as Jacobian nuclear-norm regularization, low-rank factorization, and L0-type gating avoid expert routing collapse but can reduce effective capacity or alter optimization geometry.

4. **For your setting (4xA40, 24h jobs), systems reality is the first-order constraint.**  
   Marin’s own MoE-vs-dense experience reports lower MFU for MoE and a time-dependent crossover in efficiency. This means wall-clock-normalized comparisons are mandatory.

5. **A 1e20 FLOP campaign is feasible, but only with staged gating and tight experiment hygiene.**  
   You need pilot gates, strict checkpoint/resume discipline, and a reduced first matrix before full seed expansion.

## What the Literature Says (Concise)

### MoE adaptation/alignment difficulty

- **ESFT (ACL 2024):** identifies catastrophic forgetting and expert collisions in MoE fine-tuning; proposes expert-specialized fine-tuning to reduce interference and adapter footprint.  
  Source: [ACL Anthology (ESFT)](https://aclanthology.org/2024.findings-emnlp.278/)

- **DES-MoE (2025):** frames continual fine-tuning instability as expert specialization fragmentation/drift.  
  Source: [arXiv:2502.20380](https://arxiv.org/abs/2502.20380)

- **Switch / ST-MoE lineage:** classical MoE scaling papers already emphasize router stability and balancing objectives as critical engineering knobs.  
  Sources: [Switch Transformers (JMLR)](https://www.jmlr.org/papers/v23/21-0998.html), [ST-MoE (arXiv:2202.08906)](https://arxiv.org/abs/2202.08906)

### Steering evidence

- **CAA / contrastive activation steering** demonstrates post-hoc behavior shifts without parameter updates in dense LMs.  
  Source: [CAA (ACL 2024, Microsoft page)](https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/)

- **SteerMoE (ICLR 2026 poster):** proposes expert (de)activation steering for MoE and reports measurable gains on safety/faithfulness tasks in their setting.  
  Source: [Adobe Research summary](https://research.adobe.com/publication/steermoe-steering-moe-llms-via-expert-deactivation/)  
  Note: this supports feasibility of MoE-specific steering, but does **not** establish superiority across all downstream tasks/scales.

### Direct regularization alternatives (non-MoE sparsity/compressibility)

- **Jacobian nuclear-norm regularization (NeurIPS 2024):** proposes low-cost control of Jacobian nuclear norm via decomposition/regularization, targeting robustness and generalization.  
  Source: [OpenReview](https://openreview.net/forum?id=3Yw2RrG7js)

- **L0 regularization / hard-concrete gates:** classic direct sparsity mechanism, relevant as a non-routing sparsity baseline.  
  Source: [L0 Regularization (arXiv:1712.01312)](https://arxiv.org/abs/1712.01312)

- **Sparse + low-rank adaptation methods (2025):** recent PEFT work supports joint sparse/low-rank decompositions as practical adaptation priors.  
  Source: [SLoRA (arXiv:2501.09388)](https://arxiv.org/abs/2501.09388)

## What Marin’s Public Artifacts Say (Most Relevant to Your Setup)

### Core infra and workflow

- Marin docs expose the execution primitives you need for preemptible 24h runs:
  - [Slurm executor](https://marin.readthedocs.io/en/latest/executor/slurm.html)
  - [Training config and checkpoint fields](https://marin.readthedocs.io/en/latest/training_config.html)
  - [Default train/eval/SFT steps](https://marin.readthedocs.io/en/latest/executor/steps.html)
  - [Local GPU tutorial](https://marin.readthedocs.io/en/latest/tutorials/local_gpu.html)

### Empirical lessons from Marin issues/retrospectives

- **Issue #1183 (MoE vs dense replication):** reports lower MFU for MoE; dense outperforms early, with MoE becoming better after longer wall-clock (~20h in their report context).  
  Source: [GitHub #1183](https://github.com/marin-community/marin/issues/1183)

- **Issue #1290 (optimizer evaluation):** documents controlled optimizer testing at small scales and gives practical hyperparameter precedents for Marin training experiments. For this campaign, use canonical 150M/300M naming aligned to the actual model geometries.  
  Source: [GitHub #1290](https://github.com/marin-community/marin/issues/1290)

- **Issue #764:** reports sensitivity to optimizer epsilon (notably that very small epsilon can improve some AdamW settings in their tested regimes).  
  Source: [GitHub #764](https://github.com/marin-community/marin/issues/764)

- **Issue #935 + retrospectives:** indicate z-loss behavior is phase-dependent rather than universally good/bad; Marin reports discuss both neutral/positive and problematic regimes depending on schedule phase and objective.  
  Source: [GitHub #935](https://github.com/marin-community/marin/issues/935)

- **Issue #524:** tokenizer workflow around Marin’s 130k tokenizer and data tokenization pathway.  
  Source: [GitHub #524](https://github.com/marin-community/marin/issues/524)

- **8B and 32B retrospectives:** provide concrete examples of Marin data-mixture construction and WSDS-style scheduling patterns that can be downscaled.  
  Sources: [8B retrospective](https://marin.community/reports/marin-8b-retrospective/), [32B retrospective](https://marin.community/reports/marin-32b-retrospective/)

### Code-level touchpoints (from Marin repo)

The following code paths are directly relevant for implementing your study:

- `experiments/defaults.py`  
  `default_train` and `default_sft` wrappers, plus checkpoint/config wiring and train/eval defaults.

- `experiments/simple_train_config.py`  
  runtime-critical fields including `initialize_from_checkpoint_path`, `reset_data_loader_on_init`, optimizer fields, gradient accumulation control (`per_device_parallelism`), and profiler/watch knobs.

- `experiments/simple_sft_config.py`  
  SFT defaults (batch, LR, warmup/decay, checkpoint cadence) and helper notes for microbatch vs global batch control.

- `experiments/speedrun/custom_mixtral.py`  
  Mixtral/MoE config schema used in Marin speedruns (`n_routed_experts`, `num_experts_per_tok`, `lbl_coef`, `rzl_coef`, `use_gmm`) with FLOP/parameter accounting helpers.

- `experiments/speedrun/moe_300m_activated/moe_300m_activated.py` and `experiments/speedrun/pranshu_mixtral_moe_run.py`  
  concrete MoE speedrun instantiations (e.g., 32 experts top-4 and 8 experts top-2 variants).

- `experiments/llama.py` and optimizer sweep scripts under `experiments/speedrun/*_llama_scaling/*.py`  
  reproducible 150M/300M template configs and Chinchilla-style token-step budgeting (`total_tokens = 20 * params`).

- `lib/marin/src/marin/run/slurm_run.py`  
  practical Slurm wrapper with overridable `--slurm` args and logging paths; useful as a reference even if you use cluster-native submission wrappers.

## Independent Assessment of “How Significant Is the MoE Alignment Difficulty?”

- **Significance level:** `moderate-to-high` for your project goals.  
  Reason: your endpoints are fine-tunability and steerability, exactly where MoE-specific interference/routing effects appear.

- **What it looks like in practice:**  
  - unstable or drifting expert usage under SFT/continued training,  
  - stronger run-to-run variance than dense baselines at equal nominal FLOPs,  
  - steering methods that work on dense models but degrade or become less predictable unless routing-aware methods are used.

- **Not all “sparsity” shares this exact pathology:**  
  direct-regularization models likely have fewer routing pathologies but may exhibit stronger capacity-regularization tradeoffs (e.g., underfitting or reduced headroom for behavioral control at fixed compute).

## Prescriptions

1. **Use two fairness lenses from day one:** iso-active-FLOP and iso-wall-clock.
2. **Add a quality-matched analysis layer:** compare steering/fine-tuning at matched validation perplexity checkpoints.
3. **Treat MoE routing telemetry as first-class metrics** (expert load, entropy, dropped tokens, routing shift after tuning).
4. **Start direct-sparsity with one implementation only** (nuclear-norm-inspired regularizer or low-rank+regularization), not multiple sparse methods in the first pass.
5. **Keep the first campaign small enough to finish with repeats;** avoid an oversized single-seed matrix.

## Source Index (Primary URLs)

- [Switch Transformers (JMLR)](https://www.jmlr.org/papers/v23/21-0998.html)  
- [ST-MoE (arXiv)](https://arxiv.org/abs/2202.08906)  
- [ESFT (ACL Anthology)](https://aclanthology.org/2024.findings-emnlp.278/)  
- [DES-MoE (arXiv)](https://arxiv.org/abs/2502.20380)  
- [SteerMoE (Adobe Research)](https://research.adobe.com/publication/steermoe-steering-moe-llms-via-expert-deactivation/)  
- [CAA (Microsoft Research)](https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/)  
- [Jacobian Nuclear Norm Reg. (OpenReview)](https://openreview.net/forum?id=3Yw2RrG7js)  
- [L0 Regularization (arXiv)](https://arxiv.org/abs/1712.01312)  
- [SLoRA (arXiv)](https://arxiv.org/abs/2501.09388)  
- [Marin docs](https://marin.readthedocs.io/en/latest/)  
- [Marin issue #1183](https://github.com/marin-community/marin/issues/1183)  
- [Marin issue #1290](https://github.com/marin-community/marin/issues/1290)  
- [Marin issue #764](https://github.com/marin-community/marin/issues/764)  
- [Marin issue #935](https://github.com/marin-community/marin/issues/935)  
- [Marin issue #524](https://github.com/marin-community/marin/issues/524)  
- [Marin 8B retrospective](https://marin.community/reports/marin-8b-retrospective/)  
- [Marin 32B retrospective](https://marin.community/reports/marin-32b-retrospective/)
