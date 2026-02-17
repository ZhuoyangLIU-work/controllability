# How Does Architectural Sparsity Shape Language Model Steerability?
## A Comparative Study of MoE, Regularization-Based Sparsity, and Dense Transformers

---

## 1. Introduction and Motivation

Large language models increasingly employ sparse architectures — most prominently Mixture-of-Experts (MoE) — to decouple parameter count from inference cost. Yet a growing body of evidence suggests that the advantages of MoE come with underexplored liabilities: fine-tuning MoE models is brittle, expert routing can collapse or fragment unpredictably during adaptation, and it remains unclear how sparse routing interacts with post-hoc steering interventions such as persona vectors or contrastive activation additions. Meanwhile, alternative approaches to architectural sparsity — nuclear norm regularization, structured pruning-at-training-time, and 2:4 structured sparsity — have begun to mature but lack systematic comparison with MoE on the axis that arguably matters most for deployment: *how controllable is the resulting model?*

This proposal describes a small-scale, controlled pretraining study designed to answer: **do language models with different forms of architectural sparsity differ in how they respond to fine-tuning and activation-based steering?** If so, the implications extend from practical alignment engineering to fundamental questions about how sparsity shapes a model's representational geometry.

The experiments will be conducted on the Marin open-source framework (Levanter), contributing both empirical findings and reusable infrastructure back to an open research community.

---

## 2. Background and Related Work

### 2.1 MoE: Strengths and Known Difficulties

The MoE paradigm — routing each token through a learned subset of "expert" feed-forward networks — has been validated at scale in GShard (Lepikhin et al., 2020), Switch Transformer (Fedus et al., 2021), and ST-MoE (Zoph et al., 2022). DeepSeek-V2 and Mixtral (Jiang et al., 2024) demonstrate that MoE can match or exceed dense baselines at a fraction of the active parameter cost.

However, the fine-tuning story is less clear:

- **Routing collapse and load-balancing fragility.** Auxiliary losses that keep experts evenly utilized during pretraining can cause expert overlap and suppress specialization (Mixture-of-Clustered-Experts, 2025). During fine-tuning, the balance is often disrupted: some experts are over-selected while others become dead weight.
- **Catastrophic forgetting.** Luo et al. (2023) and the MoE-CT work (2024) show that continual fine-tuning degrades expert specialization. Expert-Specialized Fine-Tuning (ESFT, EMNLP 2024) partially mitigates this by freezing non-relevant experts, but the problem is not solved in general.
- **Memory and systems overhead.** Even though only a fraction of experts are active per token, all expert parameters must reside in memory (or be efficiently offloaded), complicating small-cluster deployments.

### 2.2 Alternative Sparsity Mechanisms

A parallel line of work imposes sparsity through regularization or structural constraints rather than discrete routing:

- **Nuclear norm regularization.** Penalizing the Jacobian nuclear norm encourages locally low-rank behavior (NeurIPS 2024, arXiv:2405.14544). This is a soft, differentiable sparsity signal — no routing decisions, no load-balancing loss.
- **Structured pruning at training time.** The 2:4 structured sparsity pattern (arXiv:2404.01847) is hardware-friendly on NVIDIA GPUs and can be applied during pretraining with acceptable convergence penalty. PAT (AAAI 2025) and Dynamic Sparse Training (ICLR 2024) further develop this direction.
- **Sparse attention patterns.** The Sparse Frontier (2025) and CRISP Attention (2024) explore content-dependent or regularization-based attention sparsity as an alternative or complement to feed-forward sparsity.
- **Low-rank + sparse decomposition.** SLR and related methods factorize weight matrices into low-rank and sparse components, providing a smooth trade-off between capacity and efficiency.

What remains missing is a controlled comparison of these approaches on a *common pretraining setup*, followed by evaluation on the same steerability benchmarks.

### 2.3 Steering Language Models

Two families of post-hoc steering have emerged:

**Activation-based steering:**
- *Contrastive Activation Addition* (CAA; Rimsky et al., ACL 2024) computes steering vectors as mean activation differences between paired behavioral examples, then adds them to the residual stream at inference time.
- *Persona Vectors* (Anthropic, arXiv:2507.21509) extend this to automated extraction of persona-level trait directions, with both post-hoc and preventative (training-time) interventions.
- *Feature-Guided Activation Additions* (FGAA, arXiv:2501.09929) operate in the latent space of sparse autoencoders for more interpretable and precise steering.
- *SteerMoE* (arXiv:2509.09660) is the first work to steer MoE models specifically, via expert (de)activation rather than residual-stream injection. It achieves +20% safety and +27% faithfulness improvements — but only for pretrained MoEs, without comparing to other sparse architectures.

**Fine-tuning-based steering:**
- SFT, RLHF, and DPO remain the dominant alignment mechanisms. ESFT (EMNLP 2024) shows that MoE-specific fine-tuning strategies (freezing non-relevant experts) can reduce storage by 90% but does not compare against non-MoE sparse alternatives.

**The gap:** No work has systematically compared how *different forms of architectural sparsity* respond to the *same steering interventions*. SteerMoE is limited to MoE; CAA and persona vectors have been evaluated only on dense models. This proposal fills that gap.

### 2.4 Small-Scale Pretraining as a Research Methodology

Hoffmann et al. (2022, "Chinchilla") validated that scaling laws derived from models as small as 70M parameters predict the behavior of 70B+ parameter models. This legitimizes small-scale pretraining experiments as a methodology for discovering architectural insights that transfer, provided the experimental design respects compute-optimal frontiers and controls for confounders.

---

## 3. Research Questions

**RQ1 (Fine-tunability).** How do dense, MoE, and regularization-sparse transformers compare in fine-tuning efficiency and robustness? Specifically: for a fixed fine-tuning compute budget, which architecture best adapts to a new task distribution while retaining pretraining capabilities?

**RQ2 (Activation steering).** Do persona vectors and CAA-style steering vectors transfer equally well across architectures? When the model's feed-forward layers are sparse (via routing or regularization), does the residual stream still encode steerable trait directions?

**RQ3 (Steering mechanism differences).** For MoE models, is expert-level steering (SteerMoE-style) more effective than residual-stream steering (CAA-style)? Is there an analogous "structural" steering lever for regularization-sparse models?

**RQ4 (Interaction effects).** Does the form of sparsity interact with the steering method? For example, does nuclear-norm regularization produce representations where CAA vectors are more or less effective than in a MoE of matched active-parameter count?

---

## 4. Experimental Design

### 4.1 Architecture Conditions and Comparison Groups

All models share the same Llama-family backbone (GQA attention with n_kv_heads = n_heads/4, RMSNorm, SwiGLU activations) and differ only in the feed-forward block. For MoE, attention is shared across all experts; each expert is an independent SwiGLU FFN.

**MoE parameter arithmetic.** For an 8-expert top-2 MoE with GQA, the ratio of total to active parameters is approximately 3.0–3.6×. This arises from: active params per token = attention + 2 × expert_FFN, while total params = attention + 8 × expert_FFN. Since FFN constitutes ~70–75% of layer parameters with GQA, the ratio is driven by the expert fan-out (8/2 = 4×) applied to the FFN portion.

We structure the comparison as **two groups**, each controlling for a different notion of "fairness":

#### Group 1: Iso-Active-Parameter (controls for per-token compute)

Dense and MoE have the same active parameters per forward pass and see the same tokens. Since training FLOPs are dominated by the forward/backward pass through active parameters (C ≈ 6 × N_active × D), both models use approximately the same training FLOPs. The MoE has ~3× more total parameters — this group isolates whether that extra dormant capacity is beneficial.

| Model | Active Params | Total Params | Tokens | FLOPs (≈6 × N_active × D) |
|-------|---------------|--------------|--------|----------------------------|
| Dense-100M | 100M | 100M | 5B | 3.0 × 10^18 |
| MoE-100M | 100M | ~310M | 5B | ~3.0 × 10^18 |
| SparseReg-100M | 100M | 100M | 5B | 3.0 × 10^18 |
| Dense-300M | 300M | 300M | 3B | 5.4 × 10^18 |
| MoE-300M | 300M | ~930M | 3B | ~5.4 × 10^18 |
| SparseReg-300M | 300M | 300M | 3B | 5.4 × 10^18 |

Each cell: 2 random seeds. **Subtotal: 12 pretraining runs.**

#### Group 2: Iso-Training-FLOP (controls for total training cost)

Here we account for the fact that MoE's *actual* per-step training cost exceeds the naive 6 × N_active × D estimate due to: (a) optimizer updates over all ~3× parameters, (b) router computation, (c) memory-bandwidth cost of loading all expert weights, and (d) all-to-all communication overhead in expert-parallel setups. While the arithmetic FLOP overhead of (a)–(b) is small (<1% at typical batch sizes), the wall-clock overhead is material: published benchmarks report MoE training throughput 20–40% lower than a dense model of matched active size on the same hardware.

To create a fair "same total training cost" comparison, we **profile the MoE's actual training throughput (tokens/sec) in the pilot phase**, then size a dense baseline to consume the same wall-clock time on the same tokens. Estimated dense baseline sizes (to be pilot-refined):

| Model | Active Params | Total Params | Tokens | Estimated True Training Cost |
|-------|---------------|--------------|--------|-----------------------------|
| Dense-G2-100M | ~125–140M | ~125–140M | 5B | matched to MoE-100M |
| MoE-100M | 100M | ~310M | 5B | profiled |
| Dense-G2-300M | ~380–420M | ~380–420M | 3B | matched to MoE-300M |
| MoE-300M | 300M | ~930M | 3B | profiled |

Each cell: 2 random seeds. SparseReg models from Group 1 serve double duty (their overhead is negligible). **Subtotal: 4 additional pretraining runs** (the Group 2 dense baselines).

**Total across both groups: 16 pretraining runs + 1 dense 1B reference = 17 runs.**

### 4.2 Training Protocol

**Framework:** Marin (Levanter), JAX-based. Levanter provides deterministic data loading, distributed checkpointing, and automatic FSDP — ideal for reproducible multi-run experiments on preemptible hardware.

**Data:** We will use the Marin data pipeline (web-crawled, quality-filtered, deduplicated text). The exact data mixture mirrors Marin's published recipe to control for data confounders.

**Compute budget per run (Group 1 and shared MoE models):**

| Scale | Params (active) | Tokens | FLOPs (≈6ND) | Wall time (est.) |
|-------|-----------------|--------|---------------|------------------|
| Small | 100M | 5B | 3.0 × 10^18 | ~3–4h on 4×A40 |
| Medium | 300M | 3B | 5.4 × 10^18 | ~6–8h on 4×A40 |
| G2 Dense-Small | ~130M | 5B | ~3.9 × 10^18 | ~4–5h on 4×A40 |
| G2 Dense-Medium | ~400M | 3B | ~7.2 × 10^18 | ~8–10h on 4×A40 |

**Total compute budget breakdown:**

| Phase | FLOPs | Notes |
|-------|-------|-------|
| Pilot profiling (MoE vs dense throughput) | ~5 × 10^17 | Determines Group 2 dense sizes |
| Nuclear norm penalty sweep | ~1.5 × 10^18 | 3 values, 100M scale |
| Group 1 pretraining (12 runs) | ~5.0 × 10^19 | 6 cells × 2 seeds |
| Group 2 dense baselines (4 runs) | ~2.2 × 10^19 | 2 scales × 2 seeds |
| Fine-tuning evaluation | ~5 × 10^18 | SFT + DPO + LoRA + ESFT across all models |
| Steering evaluation | ~2 × 10^18 | CAA extraction + application |
| Dense 1B reference (1 seed) | ~6 × 10^18 | Steering sanity check at larger scale |
| Buffer | ~8 × 10^18 | Reruns, debugging |
| **Total** | **~9.5 × 10^19** | **95% of 1e20 budget** |

**Hyperparameters:** Warmup-stable-decay LR schedule, AdamW, bfloat16 mixed precision. Batch size, learning rate, and weight decay will follow Marin's published scaling recipes. The nuclear norm penalty coefficient for the Sparse-Reg condition will be swept in a small pilot (3 values, 100M scale only, ~1.5 × 10^18 additional FLOPs).

**Checkpointing:** Every 2 hours, ensuring seamless resume across 24h job boundaries. Levanter's deterministic data loading guarantees bitwise reproducibility after preemption.

### 4.3 Evaluation Phase 1: Fine-Tuning

After pretraining, each model will be fine-tuned on the politeness task (see §4.4 for task specification) with:

1. **SFT on politeness instruction data** (~5–10K examples from PoliteRewrite + Enron subsamples). Metrics: politeness classifier score (Intel Polite Guard), loss convergence speed, and forgetting (pretraining validation loss after SFT).
2. **DPO with politeness preference pairs** (~5–10K pairs; polite response = chosen, impolite = rejected, sourced from PoliteRewrite and Enron high/low-politeness pairings). Same metrics, comparing preference-based vs supervised alignment.
3. **LoRA fine-tuning** (rank 16, applied to all Q/K/V/O projection matrices in every attention layer). Same data as SFT, comparing parameter-efficient vs full fine-tuning.
4. **For MoE only:** ESFT (freeze non-selected experts). Compare against vanilla SFT.

### 4.4 Evaluation Phase 2: Activation Steering

For each pretrained (not fine-tuned) model, we will:

1. **Extract CAA steering vectors for politeness.** We use the methodology of Rimsky et al. (2024): 100 contrastive prompt pairs (polite vs. impolite framings of the same request, constructed from the Stanford Politeness taxonomy — see alignment task document), extract mean activation differences at each layer, select the layer with highest cosine similarity between in-distribution and held-out pairs (80/20 split). As a validation baseline, we also extract a **sentiment** steering vector (positive/negative) using 100 contrastive pairs — sentiment is well-established at small model scales and serves as a sanity check that the CAA pipeline itself is working.

2. **Apply steering vectors** at varying scales (α ∈ {−2, −1, 0, 1, 2}) and measure:
   - **Steering effectiveness:** Politeness classifier score shift (Intel Polite Guard, 4-class) on a held-out set of 200 evaluation prompts
   - **Strategy-level analysis:** ConvoKit politeness feature extraction (which specific strategies — hedging, deference, gratitude — change under steering?)
   - **Capability preservation:** Perplexity on a held-out general text set

3. **For MoE models additionally:** Expert activation analysis. Which experts encode politeness-related features? Does expert (de)activation (SteerMoE-style) achieve the same or better politeness steering than residual-stream CAA?

4. **Sparse autoencoder analysis** (if time permits): Train SAEs on the residual stream of each architecture and compare the interpretability and compositionality of learned features related to politeness.

### 4.5 Controls and Confounders

- **Two-group comparison structure:** Group 1 (iso-active-param) isolates the effect of MoE's dormant parameters at matched per-token compute. Group 2 (iso-training-FLOP) tests whether MoE is still advantageous when the dense baseline receives the same total training budget (accounting for MoE overhead). Together, they bracket the space of "fair" comparisons.
- **Sparse-Reg models share Group 1 baselines.** Since Sparse-Reg has the same architecture as Dense (adding only a loss penalty), its per-step cost is negligibly different from Dense, and the Group 1 dense baselines serve both Sparse-Reg and MoE comparisons.
- **Profiled FLOP matching for Group 2.** Rather than estimating MoE overhead from theory, we will measure actual training throughput (tokens/sec and FLOP/sec) in the pilot phase and size the Group 2 dense baselines accordingly. This avoids assumptions about hardware-specific overhead factors.
- **Data determinism:** All runs see identical data in identical order (Levanter's deterministic loader).
- **Random seeds:** 2 per cell, with significance testing on differences.

---

## 5. Infrastructure and Implementation Plan

### 5.1 Hardware

4× NVIDIA A40 (48GB VRAM each, 192GB total). At ~35–40% MFU (realistic for JAX on A40 with FSDP), effective throughput is ~210–240 TFLOPS. Total calendar time for all pretraining: ~5–7 days of wall time (3–4 job submissions).

### 5.2 Marin / Levanter Integration

Marin's architecture is well-suited for this study:

- **Custom architecture registration.** Levanter's `LmConfig.register_subclass()` system allows adding new model configs (e.g., `SparseRegLlamaConfig`) with minimal boilerplate. Each config defines named Haliax axes, enabling automatic sharding.
- **Custom loss functions.** The trainer accepts an arbitrary `loss_fn(model, batch) → scalar`. Adding nuclear norm regularization requires computing the Jacobian nuclear norm (or its Frobenius approximation) of the FFN block and adding it as a penalty term — straightforward in JAX with `jax.jacfwd` or `jax.jacrev`.
- **MoE support.** Levanter already supports Mixtral, meaning the MoE routing and expert infrastructure exists. We will adapt the Mixtral config to our smaller scale.
- **Experiment tracking.** Each experiment is a GitHub issue in the Marin convention; the Executor DAG tracks dependencies (tokenize → train → evaluate).

### 5.3 Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| A40 GPU not primary Levanter test target | Validate with a 1-hour pilot run before full experiments. Fall back to PyTorch-based training (e.g., LLaMA-Factory) if JAX performance is unacceptable. |
| Nuclear norm Jacobian computation is expensive | Use the Frobenius norm upper bound (O(n²) instead of O(n³)). Apply penalty only every k steps. |
| MoE load balancing at small scale may not match large-scale behavior | Compare our MoE routing statistics against published Mixtral/DeepSeek distributions. |
| 24h job time limit | Checkpoint every 2h; Levanter's deterministic resume handles this natively. |
| Steering vectors may not be meaningful at 100M–300M scale | Include a dense 1B model (single seed) as a sanity check. |

---

## 6. Expected Contributions

1. **First systematic comparison** of fine-tunability and activation steerability across dense, MoE, and regularization-sparse architectures at matched compute.
2. **Empirical evidence** on whether nuclear norm regularization (or similar soft sparsity) produces models that are easier or harder to steer than MoE.
3. **Reusable infrastructure**: custom Levanter configs for sparse-regularized training and CAA-based steering evaluation, contributed to the Marin open-source ecosystem.
4. **Practical guidelines** for Marin and the broader community on which architectural choices facilitate downstream alignment interventions.

---

## 7. Timeline

| Week | Activity |
|------|----------|
| 1 | Environment setup: Levanter on 4×A40, pilot runs, implement Sparse-Reg config |
| 2 | Nuclear norm penalty sweep (100M scale, 3 values) |
| 3–4 | Full pretraining: 12 runs (parallelized where possible) |
| 5 | Fine-tuning evaluation (SFT, DPO, LoRA, ESFT) |
| 6 | Steering vector extraction and application |
| 7 | Analysis: expert activation patterns, SAE training (if time allows) |
| 8 | Writeup and contribution back to Marin |

---

## 8. References

- Chen, R., Arditi, A., Sleight, H., Evans, O., & Lindsey, J. (2025). Persona Vectors: Monitoring and Controlling Character Traits in Language Models. arXiv:2507.21509.
- Fayyaz, M., et al. (2024). Steering MoE LLMs via Expert (De)Activation. arXiv:2509.09660.
- Fedus, W., Zoph, B., & Shazeer, N. (2021). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. arXiv:2101.03961.
- Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556.
- Lepikhin, D., et al. (2020). GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR 2021.
- Luo, Y., et al. (2023). An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-Tuning. arXiv:2308.08747.
- Nuclear Norm Regularization for Deep Learning. (2024). NeurIPS 2024, arXiv:2405.14544.
- Rimsky, N., et al. (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024, arXiv:2312.06681.
- Soo, W., & Teng, S. (2025). Interpretable Steering of LLMs with Feature Guided Activation Additions. arXiv:2501.09929.
- Turner, A. M., et al. (2023). Activation Addition: Steering Language Models Without Optimization. arXiv:2308.10248.
- Accelerating Transformer Pre-Training with 2:4 Sparsity. (2024). arXiv:2404.01847.
- Expert-Specialized Fine-Tuning for Sparse Architectural LLMs. (2024). EMNLP 2024.
- Mixture-of-Experts Meets Instruction Tuning. (2024). ICLR 2024.

---

*Prepared for academic review. Compute resources: 4× NVIDIA A40, ≤1e20 total FLOPs. Infrastructure: Marin (Levanter).*
