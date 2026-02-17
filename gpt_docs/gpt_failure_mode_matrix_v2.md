# Failure-Mode Matrix v2
## Separate Axes: Fine-Tuning Ease vs Inference-Time Scaling

Date: 2026-02-13

This matrix is designed as the diagnostic backbone for remedy exploration.

## 1) Axis A: Fine-tuning ease

| Failure Mode | Observable Symptom | Primary Metrics | Likely Root Causes | First Remedy Experiments |
|---|---|---|---|---|
| Catastrophic forgetting | Target task improves while base perplexity worsens sharply | `delta_ppl_base`, retention score | Over-specialized updates, no replay, high LR | Replay mix, lower LR, regularized adapters |
| Adaptation instability | High seed variance or divergence | success-rate across seeds, grad-norm spikes | Optimizer mismatch, brittle routing (MoE) | LR range narrowing, warmup extension, gradient clipping |
| MoE route collapse | Few experts dominate after FT | expert entropy, top-k load variance | Router overfit, weak balancing during FT | Router freeze schedule, balancing penalty anneal |
| Dead experts | Persistently near-zero usage experts | per-expert token share floor | Initialization + routing inertia | Expert dropout or router noise during FT |
| Spectral underfitting | Stable but low adaptation ceiling | steps-to-target stalls, asymptotic score ceiling | `tau` too tight, over-constrained layers | Layer-wise `tau`, constrain FFN-only, soft penalty instead of hard cap |

## 2) Axis B: Inference-time scaling effectiveness

| Failure Mode | Observable Symptom | Primary Metrics | Likely Root Causes | First Remedy Experiments |
|---|---|---|---|---|
| Early diminishing returns | Pass@k saturates quickly | AUC-ITS slope, gain/token | Correlated samples, weak proposal diversity | Temperature laddering, nucleus sweeps, anti-correlation prompts |
| Sample correlation collapse | Self-consistency votes same wrong rationale | unique-trace rate, trace edit-distance | Low diversity decoding, narrow latent modes | Diversity-promoting decoding and prompt perturbations |
| Verifier gaming | High reranker score but low true correctness | verifier-accuracy gap | Reward hacking, verifier blind spots | Multi-verifier consensus, adversarial held-out audits |
| Search instability | Large variance with small search hyperparam changes | variance across beam/depth/temperature | brittle search policy, poor stopping rules | robust search envelopes, adaptive stopping |
| Persona-vector miscalibration | Target trait shifts but unintended behaviors also drift | target-trait gain vs non-target drift, perplexity delta | entangled steering directions, layer mismatch, excessive alpha | layer-wise alpha caps, orthogonalized persona vectors, trait-specific monitors |
| Architecture-linked instability | MoE or spectral variants scale worse with compute | method x architecture interaction effect | route variance (MoE), low diversity (spectral) | architecture-specific decoding policies |

## 3) Required instrumentation

For every run/checkpoint:
- Full config hash and seed.
- Base quality metrics before adaptation.
- Fine-tune logs: gradient norms, divergence markers, checkpoint-wise retention.
- ITS logs: per-method compute usage, trace diversity statistics, verifier disagreement.
- Architecture-specific stats:
  - MoE: router entropy, expert load histogram, dropped-token fraction.
  - Spectral: per-layer `sigma_max`, active constraint fraction.

## 4) Method references for Axis B (inference-time scaling)

- CoT: https://arxiv.org/abs/2201.11903
- Self-consistency: https://arxiv.org/abs/2203.11171
- Tree of Thoughts: https://arxiv.org/abs/2305.10601
- Verifier guidance: https://arxiv.org/abs/2110.14168
- Process verification: https://arxiv.org/abs/2305.20050
- Persona Vectors (Anthropic): https://arxiv.org/abs/2507.21509
- Persona vectors research page: https://www.anthropic.com/research/persona-vectors

## 5) Spectral-constraint references

- Spectral norm regularization: https://arxiv.org/abs/1705.10941
- Spectral normalization: https://arxiv.org/abs/1802.05957
- Lipschitz regularization framework: https://arxiv.org/abs/1804.04368
