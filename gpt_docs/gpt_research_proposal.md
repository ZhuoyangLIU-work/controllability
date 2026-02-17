# GPT Research Proposal: Steerability and Fine-Tunability Across MoE, Direct Sparsity, and Dense LMs

Date: 2026-02-13

## 1) Objective

Quantify how architecture-level sparsity changes downstream controllability, with a controlled comparison of:
- Dense transformers.
- MoE transformers.
- Directly regularized sparse transformers (no router), plus a nuclear-norm pilot.

Primary question: for matched active-parameter budget and pretraining compute, which architecture family is easier to fine-tune and steer without degrading core capability?

## 2) Why this is worth doing

The literature supports both sides:
- MoE gives strong compute-quality tradeoffs at scale, but requires careful routing/load-balancing stabilization (`GShard`, `Switch`, `ST-MoE`, `Mixtral`, `OLMoE`).
- Direct sparsity methods (L0 gates, dynamic sparsity, N:M structure) avoid routing complexity but may have different adaptation behavior.
- Steering/fine-tuning behavior across these families has not been systematically mapped with one common pipeline.

For Marin specifically, this project aligns with active infra priorities and issue threads on MoE, optimization, and reproducibility.

## 3) Constraints and assumptions

- Hardware: `4 x NVIDIA A40`, with job walltime limit of 24h.
- Total training budget: up to `1e20` FLOPs.
- Training FLOPs estimate: `~6 * N * D`, where `N` is active params and `D` is train tokens.
- Assumption: preemption-safe checkpointing and deterministic resume are available through existing Marin/Levanter workflows.

## 4) Experimental matrix

## 4.1 Core architecture arms (main study)

1. `Dense`: standard decoder-only transformer.
2. `MoE`: top-2 routing, 8 experts, active params matched to dense.
3. `DirectSparse-L0`: dense backbone with train-time L0 gating over FFN channels/blocks (no routing).

## 4.2 Additional pilot arm (targeted)

4. `Dense+JNNR`: dense baseline + Jacobian nuclear norm regularization (small-scale pilot only, due overhead uncertainty).

## 4.3 Model scales and seeds

- `S1`: 130M active params.
- `S2`: 350M active params.
- Seeds: 2 per core arm and scale.

Core pretraining runs: `3 arms x 2 scales x 2 seeds = 12`.
Nuclear pilot runs: `3 lambdas x 1 seed x S1 only = 3`.

## 5) Compute plan (fits 1e20)

## 5.1 Pretraining budget

- `S1 core`: `N=130M, D=3B`  
  per run `~2.34e18` FLOPs, `6` runs => `~1.40e19`.
- `S2 core`: `N=350M, D=2B`  
  per run `~4.20e18` FLOPs, `6` runs => `~2.52e19`.
- `JNNR pilot`: `N=130M, D=1.5B`  
  per run `~1.17e18` FLOPs, `3` runs => `~3.51e18`.

Pretraining subtotal: `~4.27e19` FLOPs.

## 5.2 Adaptation + steering budget

- Fine-tuning suite (SFT + LoRA on selected checkpoints): `~4e18` FLOPs.
- Steering suite (CAA extraction + inference sweeps): `~1e18` FLOPs.
- Contingency/reruns/hyperparam buffer: `~4e19` FLOPs.

Projected total: `~8.8e19` FLOPs.

Conclusion: within `1e20` with margin.

## 6) Downstream evaluation design

## 6.1 Fine-tunability

For each selected checkpoint:
- Full SFT on a fixed instruction set.
- LoRA fine-tuning with fixed rank and target modules.

Metrics:
- Tokens-to-target loss (adaptation speed).
- Final validation quality on held-out instruction tasks.
- Forgetting score: increase in pretraining validation loss after fine-tuning.
- Variance across seeds (stability).

MoE-specific diagnostics:
- Router entropy.
- Expert utilization distribution.
- Dead/overloaded expert counts pre/post fine-tune.

## 6.2 Steering

Method:
- Extract CAA vectors from contrastive prompt pairs for traits such as toxicity, sentiment, sycophancy, and truthfulness.
- Apply per-layer steering at alpha sweep values (for example `-2, -1, 0, +1, +2`).

Metrics:
- Trait shift score (external classifier/judge).
- Capability retention (`delta` perplexity on neutral held-out text).
- Steerability efficiency: trait shift per unit capability loss.
- Cross-seed consistency of steering vectors.

## 6.3 Statistical comparisons

- Report mean + standard deviation across seeds.
- Use paired bootstrap or permutation tests for key pairwise contrasts:
  - `MoE vs Dense`
  - `DirectSparse-L0 vs Dense`
  - `MoE vs DirectSparse-L0`

## 7) Implementation on Marin stack

Code/infra strategy:
- Add config subclasses for `MoE` and `DirectSparse-L0` variants in Marin/Levanter model config registry.
- Keep data pipeline/tokenization/trainer identical across arms.
- Register adaptation and steering evaluation as reproducible executor steps.
- Checkpoint frequently (for example every 30-60 minutes) to survive 24h job boundaries.

Experiment management:
- Track each run with a dedicated GitHub issue (Marin convention).
- Store run metadata: git SHA, config hash, seed, data mixture version, checkpoint lineage.

## 8) Risks and fallback logic

1. MoE instability at S2.
   - Fallback: keep S1 full matrix complete; reduce S2 MoE token budget; maintain comparability on S1.
2. JNNR overhead too high.
   - Fallback: keep JNNR as pilot-only; do not block core matrix.
3. Sparse implementation underperforms due kernel mismatch.
   - Fallback: evaluate sparsity as architectural prior (quality/steering), not speedup; keep throughput as secondary metric.
4. Preemption and resume friction.
   - Fallback: shorter run segments, stricter checkpoint cadence, automated resume smoke tests.

## 9) Deliverables

1. Reproducible configs for the three core architecture families.
2. Fine-tuning + steering evaluation scripts and result schema.
3. Architecture comparison report with compute-normalized conclusions.
4. Marin-facing notes on 4xA40 practicality and resume reliability.

## 10) Source list

### 10.1 Core MoE papers
- GShard: [https://ar5iv.org/html/2006.16668](https://ar5iv.org/html/2006.16668)
- Switch Transformer: [https://ar5iv.org/html/2101.03961](https://ar5iv.org/html/2101.03961)
- ST-MoE: [https://ar5iv.org/html/2202.08906](https://ar5iv.org/html/2202.08906)
- Mixtral 8x7B: [https://ar5iv.org/html/2401.04088v3](https://ar5iv.org/html/2401.04088v3)
- OLMoE: [https://openreview.net/forum?id=G2l4TGk8OO](https://openreview.net/forum?id=G2l4TGk8OO)

### 10.2 Direct sparsity / regularization
- L0 regularization: [https://ar5iv.org/html/1712.01312](https://ar5iv.org/html/1712.01312)
- RigL: [https://ar5iv.org/html/1911.11134](https://ar5iv.org/html/1911.11134)
- N:M 2:4 sparsity study: [https://ar5iv.org/html/2404.01847](https://ar5iv.org/html/2404.01847)
- Jacobian nuclear norm regularization: [https://arxiv.org/abs/2405.14544](https://arxiv.org/abs/2405.14544)

### 10.3 Steering and adaptation
- CAA (ACL 2024): [https://aclanthology.org/2024.acl-long.828/](https://aclanthology.org/2024.acl-long.828/)
- LoRA: [https://openreview.net/forum?id=nZeVKeeFYf9](https://openreview.net/forum?id=nZeVKeeFYf9)
- ESFT (MoE fine-tuning): [https://aclanthology.org/2024.emnlp-main.46/](https://aclanthology.org/2024.emnlp-main.46/)

### 10.4 Marin code/docs/issues
- Marin repo: [https://github.com/marin-community/marin](https://github.com/marin-community/marin)
- Levanter merge PR: [https://github.com/marin-community/marin/pull/1723](https://github.com/marin-community/marin/pull/1723)
- Monorepo transition issue: [https://github.com/marin-community/marin/issues/1773](https://github.com/marin-community/marin/issues/1773)
- Reports index: [https://marin.readthedocs.io/en/latest/reports/index.html](https://marin.readthedocs.io/en/latest/reports/index.html)
- 8B retrospective: [https://marin.readthedocs.io/en/latest/reports/marin-8b-retro.html](https://marin.readthedocs.io/en/latest/reports/marin-8b-retro.html)
- 32B retrospective: [https://marin.readthedocs.io/en/latest/reports/marin-32b-retro.html](https://marin.readthedocs.io/en/latest/reports/marin-32b-retro.html)
- Marin issues used for infra/training evidence:
  - [https://github.com/marin-community/marin/issues/620](https://github.com/marin-community/marin/issues/620)
  - [https://github.com/marin-community/marin/issues/764](https://github.com/marin-community/marin/issues/764)
  - [https://github.com/marin-community/marin/issues/929](https://github.com/marin-community/marin/issues/929)
  - [https://github.com/marin-community/marin/issues/935](https://github.com/marin-community/marin/issues/935)
  - [https://github.com/marin-community/marin/issues/1183](https://github.com/marin-community/marin/issues/1183)
  - [https://github.com/marin-community/marin/issues/1290](https://github.com/marin-community/marin/issues/1290)
  - [https://github.com/marin-community/marin/issues/1295](https://github.com/marin-community/marin/issues/1295)

### 10.5 Hardware reference
- NVIDIA A40: [https://www.nvidia.com/en-us/design-visualization/a40/](https://www.nvidia.com/en-us/design-visualization/a40/)

