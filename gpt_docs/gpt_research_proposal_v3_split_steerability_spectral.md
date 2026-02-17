# Research Proposal v3 (Revised)
## Fine-Tuning Ease vs Inference-Time Scaling, with Spectral-Constraint Architectures

Date: 2026-02-13

This version explicitly separates the two meanings of “steerability”:
1. **Fine-tuning ease** (adaptation-time steerability).
2. **Inference-time scaling effectiveness** (test-time compute steerability).

It also adds a new architecture family formed by **imposing spectral constraints on weight matrices**.

## 1) Core objective

Build a failure-mode-first understanding of how architecture choices affect:
- the ease and stability of fine-tuning, and
- the effectiveness of inference-time scaling methods.

The goal is not only ranking architectures, but identifying **where and why each approach breaks**, so remedy work can be targeted.

## 2) Architecture families (including spectral conversions)

## 2.1 Baselines

1. `Dense`
2. `MoE` (top-2 routing; fixed expert count)
3. `DirectSparse` (non-router sparsity baseline, e.g., L0-gated FFN or dynamic sparse FFN)

## 2.2 Spectral-constrained variants (new)

4. `Dense-SN`: Dense model with spectral constraints on selected linear layers.
5. `MoE-SN`: MoE model with spectral constraints on expert FFNs (and optionally router projection).

Conversion options (to compare):
- **Hard constraint**: project/clip to `sigma_max(W) <= tau`.
- **Soft penalty**: add `lambda * max(0, sigma_max(W)-tau)^2`.
- **Reparameterization**: `W = g * W_hat / sigma_max(W_hat)` (power-iteration estimate).

Primary references:
- Spectral norm regularization: https://arxiv.org/abs/1705.10941
- Spectral normalization: https://arxiv.org/abs/1802.05957
- Lipschitz-constrained NN regularization: https://arxiv.org/abs/1804.04368

## 3) Two separate research tracks

## Track A: Fine-tuning ease

### A1) Question

At matched base capability, which architecture adapts fastest and most safely to new objectives?

### A2) Metrics

- **Data efficiency**: examples-to-target performance.
- **Optimization efficiency**: steps/GPU-hours-to-target.
- **Stability**: divergence rate, loss spikes, gradient explosion incidents.
- **Retention**: delta pretraining perplexity after adaptation.
- **PEFT efficiency**: quality vs trainable parameter count (LoRA/full FT/router-only).

### A3) Failure modes to surface

1. **Catastrophic forgetting** (large retention loss after FT).
2. **Adaptation fragility** (high seed variance, frequent divergence).
3. **MoE route collapse** (few experts dominate after FT).
4. **Dead experts** or persistent under-utilization.
5. **Spectral over-constraining** (underfitting; limited adaptation headroom).

## Track B: Inference-time scaling effectiveness

### B1) Question

How much capability gain is obtained per unit extra inference compute, and where do methods fail?

### B2) Methods to compare

- CoT baseline and greedy decoding.
- Self-consistency (`k` sampled chains + vote).
- Best-of-`N` sampling + verifier/reranker.
- Tree/beam-style deliberative search.
- Persona-vector steering (Anthropic-style activation steering) with trait-targeted vector injection and monitoring.

Key references:
- CoT prompting: https://arxiv.org/abs/2201.11903
- Self-consistency: https://arxiv.org/abs/2203.11171
- Tree of Thoughts: https://arxiv.org/abs/2305.10601
- Verifier-guided scaling: https://arxiv.org/abs/2110.14168
- Process verification: https://arxiv.org/abs/2305.20050
- Persona Vectors (Anthropic): https://arxiv.org/abs/2507.21509
- Persona vectors research page: https://www.anthropic.com/research/persona-vectors

### B3) Metrics

- **Quality-vs-compute curve** (accuracy/pass@k vs generated tokens or wall-time).
- **AUC-ITS**: area under quality-vs-compute curve.
- **Reliability**: calibration and variance across seeds/prompts.
- **Latency overhead**: median/p95 response time.
- **Compute-normalized gain**: marginal quality per extra 1e6 generated tokens.
- **Persona steering fidelity**: target-trait shift per unit intervention strength.
- **Persona collateral cost**: non-target capability/perplexity degradation at matched trait shift.

### B4) Failure modes to surface

1. **Diminishing returns early** (flat scaling curve).
2. **Sample correlation collapse** (self-consistency fails to diversify).
3. **Verifier over-optimization** (high reranker score, low true correctness).
4. **Search instability** (high sensitivity to temperature/beam/stop criteria).
5. **Persona-vector miscalibration** (overshoot, trait entanglement, or non-target behavior drift).
6. **Architecture-specific instability**:
   - MoE routing variance across sampled chains.
   - Spectral-constrained models producing low-diversity reasoning traces.

## 4) Experimental design

## 4.1 Pretraining matrix

- Architectures: `Dense`, `MoE`, `DirectSparse`, `Dense-SN`, `MoE-SN`.
- Scales: `~120M` and `~300M` active parameters.
- Seeds: `2`.

Core runs: `5 x 2 x 2 = 20`.

## 4.2 Compute budget fit (<=1e20 FLOPs)

Use `FLOPs ~ 6 * N_active * D_tokens`.

Illustrative allocation:
- Small scale: `N=1.2e8`, `D=2.0e9` => `1.44e18` per run.
- Medium scale: `N=3.0e8`, `D=1.5e9` => `2.70e18` per run.

Pretraining subtotal:
- `10 * 1.44e18 + 10 * 2.70e18 = 4.14e19`.

Post-training analysis budget:
- Fine-tuning suite: `~8e18`.
- Inference-time scaling suite: `~1.2e19` (multiple methods x tasks).
- Ablation/failure-repro buffer: `~3.0e19`.

Total projected: `~8.3e19` FLOPs.

## 4.3 Task selection

Use two task sets so track A and B are separately meaningful:
- **Fine-tuning set**: instruction-following and domain adaptation tasks.
- **Inference-time scaling set**: multi-step reasoning tasks where test-time compute is known to matter.

Keep evaluation at matched base-quality checkpoints to avoid confounding undertrained vs better-trained models.

## 5) Marin execution plan (practical)

- Use Marin issue-driven experiment tracking for each run family.
- Store per-run metadata: commit SHA, config hash, seed, checkpoint lineage.
- For 24h limits: checkpoint every 30-60 minutes and enforce deterministic resume policy.

Marin references:
- Repo: https://github.com/marin-community/marin
- First experiment workflow: https://marin.readthedocs.io/en/latest/getting_started/first_experiment.html
- MoE infra issue: https://github.com/marin-community/marin/issues/929
- OLMoE comparison issue: https://github.com/marin-community/marin/issues/1183

## 6) Failure-mode-first remedy roadmap (follow-on phase)

After baseline failure mapping, run targeted remedy mini-experiments:

### For fine-tuning failures

- MoE route collapse -> router freezing schedules, load-balance warm restart, expert dropout.
- Forgetting -> mixed replay and retention-weighted losses.
- Spectral underfitting -> layer-wise `tau` schedules, constrain FFN only.

### For inference-time scaling failures

- Sample correlation -> diversity-aware sampling schedules.
- Verifier hacking -> adversarial held-out checks + multiple verifiers.
- Search instability -> robust hyperparameter envelopes and confidence gating.
- Persona-vector miscalibration -> layer-wise steering caps, trait-orthogonalization, and online drift monitors.

## 7) Deliverables

1. Two separate benchmark suites and result tables:
   - Fine-tuning ease.
   - Inference-time scaling effectiveness.
2. Failure-mode taxonomy with measured incidence and severity by architecture.
3. Spectral-constraint implementation notes (`Dense-SN`, `MoE-SN`) for Marin.
4. Prioritized remedy plan driven by observed failures, not assumptions.
