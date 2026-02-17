# Independent Research Proposal
## Architecture Sparsity vs Steerability in LMs (Dense vs MoE vs Direct-Sparsity)

Date: 2026-02-13  
Environment constraints: `4 x A40`, max `24h` uninterrupted per job, total budget up to `1e20` training FLOPs.

## 1) Problem statement

You want to quantify whether MoE’s known operational complexity is justified when the downstream objective is **controllability** (fine-tuning + steering), not only pretraining loss.

The proposal compares:
1. Dense transformer baseline.
2. MoE transformer baseline.
3. Direct-sparsity baseline without routers.

The primary target metric is **steering efficiency at matched base capability**.

## 2) Research questions and hypotheses

### RQ1: Is MoE “hard” enough to matter on this hardware?

Hypothesis H1: On 4xA40, MoE underutilization/routing overhead will be measurable in wall-clock efficiency, especially at short horizons.

Supporting background:
- GShard / Switch / ST-MoE:
  - https://arxiv.org/abs/2006.16668
  - https://arxiv.org/abs/2101.03961
  - https://arxiv.org/abs/2202.08906
- Marin MoE issue evidence:
  - https://github.com/marin-community/marin/issues/1183

### RQ2: Does direct sparsity improve adaptation control?

Hypothesis H2: A direct-sparsity model (no router) will have simpler operational behavior and potentially smoother fine-tuning dynamics than MoE under equal active compute.

Candidate references:
- L0 regularization: https://arxiv.org/abs/1712.01312
- RigL: https://arxiv.org/abs/1911.11134
- 2:4 sparsity context: https://arxiv.org/abs/2404.01847

### RQ3: Which architecture is easiest to steer without collateral degradation?

Hypothesis H3: MoE may allow localized adaptation (router/expert targeting), but dense/direct-sparse may provide more stable activation-space steering.

Steering/adaptation references:
- CAA: https://aclanthology.org/2024.acl-long.828/
- LoRA: https://openreview.net/forum?id=nZeVKeeFYf9
- ESFT (MoE): https://aclanthology.org/2024.emnlp-main.46/

## 3) Model arms and scope

## 3.1 Core arms (required)

1. `Dense`
2. `MoE` (top-2, fixed expert count)
3. `DirectSparse` (no routing; start with L0-style or sparse-gated FFN)

## 3.2 Optional pilot arm

4. `Dense+JNNR` (Jacobian nuclear norm regularization):
- https://arxiv.org/abs/2405.14544

Reason for pilot-only: likely higher training overhead and more sensitive tuning.

## 3.3 Scale and seeds

- Scale A: ~120M active parameters
- Scale B: ~300M active parameters
- 2 seeds per core arm

Core pretraining runs: `3 arms x 2 scales x 2 seeds = 12 runs`

## 4) Compute and schedule

Use dense approximation:
`FLOPs ~ 6 * N_active * D_tokens`

Example budget that fits your envelope:
- Scale A run: `N=1.2e8`, `D=3e9` -> `~2.16e18`
- Scale B run: `N=3.0e8`, `D=2e9` -> `~3.6e18`

12-run pretraining subtotal:
- `6 x 2.16e18 + 6 x 3.6e18 = ~3.456e19`

Reserve:
- Fine-tuning + steering: `~6e18`
- Ablations/retries/instability buffer: `~4e19`

Total projected: `~8.1e19` FLOPs (within `1e20`).

## 5) Experimental protocol

## 5.1 Pretraining phase

Control variables across arms:
- Same tokenizer/data mixture.
- Same sequence length and optimizer family.
- Same logging cadence and evaluation checkpoints.

Collect per-run:
- Train/val loss and perplexity.
- Throughput tokens/sec, effective MFU.
- Stability diagnostics (grad norm spikes, NaNs).
- For MoE: routing entropy, expert load variance, token-drop rate.

## 5.2 Fine-tuning phase

For each arm at matched base-quality checkpoints:
- Full SFT.
- LoRA with fixed rank and target modules.
- MoE-specific variant: router-only and subset-expert adaptation.

Metrics:
- Steps/tokens to reach adaptation target.
- Final task quality.
- Forgetting score (delta in base validation perplexity).

## 5.3 Steering phase

Use CAA on 3-4 behavior axes (for example: toxicity, sentiment, sycophancy, helpfulness):
- Extract contrastive direction vectors.
- Apply per-layer alpha sweeps.
- Measure shift vs capability retention.

Report:
- Trait shift per alpha.
- Perplexity delta on neutral held-out set.
- Cross-seed consistency of steering vectors.

## 6) Marin execution plan

Use Marin’s existing experiment process and issue-based tracking:
- Repo: https://github.com/marin-community/marin
- Docs: https://marin.readthedocs.io/en/latest/
- Reports archive: https://marin.readthedocs.io/en/latest/reports/index.html
- First experiment/rerun flow: https://marin.readthedocs.io/en/latest/getting_started/first_experiment.html

Operational pattern for 24h limit:
1. Short checkpoint intervals (30-60 min).
2. Resume-on-failure policy in job wrapper.
3. One GitHub issue per run family (dense/moe/direct-sparse) with exact config hash.

Relevant Marin issue precedent:
- MoE tracking: https://github.com/marin-community/marin/issues/929
- OLMoE comparison: https://github.com/marin-community/marin/issues/1183
- Optimizer studies: https://github.com/marin-community/marin/issues/1290
- 32B campaign tracking: https://github.com/marin-community/marin/issues/1295

## 7) Risks and mitigation

1. MoE instability at mid-scale.
   - Mitigation: stabilize on small scale first; only then scale tokens/params.
2. Direct-sparsity implementation complexity.
   - Mitigation: pick one concrete sparse method first; defer alternatives.
3. Nuclear penalty overhead too high.
   - Mitigation: keep JNNR pilot-only, not in the core matrix.
4. 24h interruptions harming comparability.
   - Mitigation: fixed checkpoint policy and strict resume protocol across all arms.

## 8) Deliverables

1. Reproducible experiment matrix (configs + seeds + run metadata).
2. Comparison report with three normalizations:
   - iso-token,
   - iso-wall-clock,
   - iso-quality checkpoint.
3. Steering/fine-tuning dashboard tables for architecture choice.
4. Marin-facing recommendations on when MoE is worth the complexity for controllability-focused use cases.

