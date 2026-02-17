# Research Proposal

## Title
Fine-Tunability and Inference-Time Steerability Across Dense, MoE, and Direct-Regularization Sparse Language Models on Marin Infrastructure

## Project Summary

This project will run a controlled pretraining and adaptation study to answer a practical alignment question raised by Marin collaborators: **how architecture choice (dense vs MoE vs direct-regularization sparsity) changes downstream controllability**.

The key comparison is not only pretraining quality, but also:
- sample/compute efficiency of fine-tuning,
- robustness of behavior control under distribution shift,
- and effectiveness-cost tradeoffs of inference-time steering.

All runs are designed for your environment constraints: **4x A40 GPUs per run, max 24h uninterrupted jobs, and aggregate campaign budget near 1e20 training FLOPs**.

## Why This Is Worth Doing

Marin has already documented MoE-vs-dense training behavior in public issues, including lower MoE MFU and a time-dependent efficiency crossover. At the same time, recent MoE adaptation papers report post-pretraining interference and expert drift, while direct regularization alternatives claim smoother optimization and robustness. This creates a clear, unresolved empirical gap that is directly useful to Marin’s roadmap.

## Research Questions

1. **RQ1: Fine-tunability**
How much compute/data is required to hit target behavior after pretraining for each architecture class?

2. **RQ2: Inference-time steerability**
At matched base quality, which architecture supports larger behavior shifts per unit steering strength with less capability regression?

3. **RQ3: Mechanistic transfer**
Do dense steering methods (e.g., CAA-style residual steering) transfer cleanly to MoE and direct-regularization sparse models, or is architecture-aware steering necessary?

4. **RQ4: Systems-constrained fairness**
Do conclusions change under iso-active-FLOP vs iso-wall-clock comparisons on 4xA40 hardware?

## Hypotheses (Pre-Registered)

1. **H1:** MoE can outperform dense in quality-per-active-FLOP but has higher adaptation variance and stronger dependence on routing-specific tuning choices.
2. **H2:** Direct-regularization sparse models will be easier to stabilize than MoE under your hardware constraints, but may trade off top-end quality headroom.
3. **H3:** Inference-time steering transfer is architecture dependent; MoE benefits more from routing/expert-aware steering than dense-style residual-only steering.

## Proposed Contributions

1. A source-backed comparison of controllability across three architecture families under matched constraints.
2. A reproducible Marin experiment package (configs + logging specs + evaluation scripts) for 24h preemptible GPU workflows.
3. Practical recommendations for Marin on when MoE complexity is justified for alignment-sensitive downstream use.

## Study Design (High Level)

- **Architectures:** Dense, MoE (8 experts, top-2), Sparse-Reg (dense backbone + direct regularization)
- **Scales:** 150M and 300M active-parameter tiers (aligned to Marin presets; 150M uses `llama_150m` geometry and 300M uses `llama_300m`)
- **Fairness groups:** Group 1 iso-active-FLOP matrix, plus Group 2 iso-wall-clock checkpoint-matched analysis from the same runs
- **Seeds:** staged (pilot 1 seed, core 2 seeds, expand to 3 seeds only where needed)
- **Training metrics:** perplexity, throughput, MFU, instability counters
- **MoE metrics:** expert load variance, router entropy, dropped-token rate, routing shift after SFT
- **Adaptation modes:** full SFT, LoRA, and MoE-specific selective updates
- **Inference steering:** CAA-style vector steering + MoE expert gating variant
- **Budget snapshot (synced to execution spec):** Group 1 pretraining `7.56e19` FLOPs + pilot/adaptation `2.4e19` FLOPs = total `~9.96e19`; estimated compute-only wall time `~132-307h` at `210-90 TF/s` effective throughput (about `6-13` 24h job blocks with normal overhead)

## Decision Criteria

The final recommendation to Marin will use three explicit criteria:

1. **Control Efficiency:** behavior gain per unit adaptation cost
2. **Control Robustness:** run-to-run variance and collateral capability loss
3. **Operational Practicality:** wall-clock and stability under 24h requeue constraints

## Risks and Mitigations

1. **MoE instability on 4xA40**
   - Mitigation: small pilot gate, strict routing telemetry, conservative router settings before scale-up.

2. **Regularization overhead too high (nuclear-norm-style penalties)**
   - Mitigation: apply penalty every K steps and/or on layer subsets first; keep fallback regularizer ready.

3. **Confounded comparisons from mismatched base quality**
   - Mitigation: evaluate steering and SFT at matched validation-PPL checkpoints, not just matched token count.

## Deliverables

1. `gpt_new_docs/01_independent_findings_and_source_survey.md`
2. `gpt_new_docs/03_experiment_design_4xa40_1e20.md`
3. Marin-ready experiment and evaluation checklist with concrete defaults for your cluster workflow.

## Core Sources

- [Marin issue #1183](https://github.com/marin-community/marin/issues/1183)  
- [Marin issue #1290](https://github.com/marin-community/marin/issues/1290)  
- [Marin issue #764](https://github.com/marin-community/marin/issues/764)  
- [Marin issue #935](https://github.com/marin-community/marin/issues/935)  
- [Marin docs (train/exec)](https://marin.readthedocs.io/en/latest/)  
- [ESFT (ACL)](https://aclanthology.org/2024.findings-emnlp.278/)  
- [DES-MoE](https://arxiv.org/abs/2502.20380)  
- [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html)  
- [CAA steering](https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/)  
- [Jacobian nuclear-norm regularization](https://openreview.net/forum?id=3Yw2RrG7js)
