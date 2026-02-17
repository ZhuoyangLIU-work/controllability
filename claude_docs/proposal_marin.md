# Understanding Fine-Tunability and Steerability Across Sparse Architectures
## A Contribution to the Marin Open Lab

---

## Summary

We propose using the Marin framework to run a controlled pretraining study comparing **dense**, **MoE**, and **regularization-sparse** transformer architectures on a dimension that Marin has identified as an open question: **how well do differently-architected pretrained models respond to downstream adaptation (fine-tuning and activation-based steering)?**

All experiments will be conducted in Levanter, contributing reusable configs and evaluation code back to the Marin ecosystem. The results will directly inform Marin's architecture decisions for future models.

**Compute envelope:** 4× A40 GPUs, ≤1e20 total FLOPs, 24h job windows.

---

## Why This Matters for Marin

Marin's mission is to make foundation model research fully open and reproducible. Current Marin models (8B, 32B) are dense Llama-style transformers. As the community explores scaling further, architecture choices — particularly around sparsity — become critical. The MoE approach (used by Mixtral, DeepSeek-V2/V3, and others) offers attractive FLOP-efficiency, but introduces complications that Marin has not yet systematically studied:

1. **Fine-tunability is not well understood.** Marin's team has noted that understanding how pretrained models respond to fine-tuning is not something Marin has investigated, but would very much like to know. This proposal directly addresses that gap.

2. **Architecture-dependent alignment properties.** If Marin eventually ships MoE models, the community needs to know whether existing steering and alignment techniques (persona vectors, activation additions) still work — or whether MoE requires fundamentally different approaches.

3. **Alternatives to MoE deserve evaluation.** Nuclear norm regularization and structured sparsity are simpler to implement and avoid MoE's load-balancing headaches. If they produce models that are equally capable *and easier to align*, that's a finding with immediate practical value.

---

## What We'll Build on Top of Marin

### New Levanter Components

**1. Sparse-Regularized Llama Config (`SparseRegLlamaConfig`)**

A variant of the existing `LlamaConfig` that adds a nuclear norm penalty to the FFN Jacobian during training. Implementation approach:

- Register as `LmConfig.register_subclass("sparse_reg_llama")`
- Add config fields: `nuclear_norm_weight` (float), `nuclear_norm_every_k_steps` (int, for amortization)
- Override the loss function to include the penalty term
- The penalty uses JAX's autodiff to compute a Frobenius approximation of the Jacobian nuclear norm — no SVD needed, so it's tractable at scale

This is a clean, modular addition. The base Llama architecture (attention, normalization, tokenizer) is unchanged; only the FFN loss is augmented.

**2. Small-Scale MoE Config (`SmallMoELlamaConfig`)**

Levanter already supports Mixtral. We'll create a scaled-down config:
- 8 experts, top-2 routing
- 100M and 300M *active* parameter variants
- Shared attention across experts (standard MoE design)
- Configurable auxiliary loss weight for load balancing

**3. Steering Evaluation Pipeline**

An `ExecutorStep` that:
- Takes a pretrained checkpoint as input
- Extracts Contrastive Activation Addition (CAA) steering vectors for politeness (primary) and sentiment (validation baseline) using 100 contrastive prompt pairs each
- Applies vectors at varying scales and measures effectiveness via Intel Polite Guard (4-class classifier) and ConvoKit strategy-level features
- Outputs structured evaluation results (JSON) compatible with Marin's experiment tracking

This pipeline will be reusable for any future Marin model.

**4. Fine-Tuning Evaluation Step**

An `ExecutorStep` for systematic fine-tuning comparison:
- SFT with politeness instruction data
- DPO with politeness preference pairs (polite = chosen, impolite = rejected)
- LoRA fine-tuning (rank 16, applied to all Q/K/V/O attention projections)
- MoE-specific: Expert-Specialized Fine-Tuning (ESFT)
- Standardized metrics: politeness classifier score, pretraining loss retention, convergence speed

---

## Experiment Design

### Comparison Structure

We run **two comparison groups** to ensure robust conclusions. Each group controls for a different notion of "fairness" when comparing MoE against dense models.

**MoE parameter arithmetic.** For our 8-expert top-2 MoE with GQA (n_kv_heads = n_heads/4) and SwiGLU: the FFN constitutes ~70–75% of per-layer parameters, and only 2 of 8 experts are active per token. This gives a total-to-active parameter ratio of ~3.0–3.6×. We use 3.1× in the tables below (exact value depends on the d_model/d_ff ratio at each scale).

#### Group 1: Iso-Active-Parameter

Matches active parameters and tokens between dense and MoE. Since training FLOPs are dominated by forward/backward through active params (C ≈ 6 × N_active × D), both use approximately the same FLOPs. MoE has ~3× more total params — any advantage comes from that dormant capacity.

| Model | Active Params | Total Params | Tokens | Sparsity Mechanism |
|-------|---------------|--------------|--------|--------------------|
| Dense-100M | 100M | 100M | 5B | None |
| MoE-100M | 100M | ~310M | 5B | 8-expert top-2 routing |
| SparseReg-100M | 100M | 100M | 5B | Nuclear norm regularization |
| Dense-300M | 300M | 300M | 3B | None |
| MoE-300M | 300M | ~930M | 3B | 8-expert top-2 routing |
| SparseReg-300M | 300M | 300M | 3B | Nuclear norm regularization |

Each cell: 2 seeds. **Subtotal: 12 runs.**

#### Group 2: Iso-Training-FLOP

Accounts for MoE's real-world training overhead (optimizer updates across all ~3× params, router computation, memory bandwidth for loading experts, expert-parallel communication). The arithmetic FLOP overhead is small, but wall-clock overhead is typically 20–40%. We **profile MoE throughput in the pilot**, then size a dense baseline to consume the same wall-clock on the same tokens.

| Model | Active Params | Total Params | Tokens | Notes |
|-------|---------------|--------------|--------|-------|
| Dense-G2-100M | ~125–140M | ~125–140M | 5B | Sized to match MoE-100M wall-clock |
| Dense-G2-300M | ~380–420M | ~380–420M | 3B | Sized to match MoE-300M wall-clock |

Each cell: 2 seeds. SparseReg models from Group 1 serve double duty. **Subtotal: 4 additional runs.**

**Total across both groups: 16 pretraining runs + 1 dense-1B reference = 17 runs.**

### Training Details

- **Data:** Marin's published data pipeline and mixture (web-crawled, filtered, deduplicated)
- **Tokenizer:** `stanford-crfm/marin-tokenizer`
- **Schedule:** Warmup-stable-decay, following Marin's 8B recipe scaled down
- **Precision:** bfloat16 mixed precision (params in float32, compute in bfloat16)
- **Optimizer:** AdamW, weight decay 0.1
- **Tokens per run:** 3–5B (Chinchilla-adjacent for these scales)

### Compute Budget

| Activity | FLOPs | Wall Time (est.) |
|----------|-------|------------------|
| Pilot profiling (MoE vs dense throughput) | ~5 × 10^17 | ~2h |
| Nuclear norm penalty sweep (100M, 3 values) | ~1.5 × 10^18 | ~3h |
| Group 1 pretraining (12 runs) | ~5.0 × 10^19 | ~60h (~3 jobs) |
| Group 2 dense baselines (4 runs) | ~2.2 × 10^19 | ~28h (~2 jobs) |
| Fine-tuning evaluation (all 17 models) | ~6 × 10^18 | ~7h |
| Steering evaluation (all 17 models) | ~3 × 10^18 | ~4h |
| Dense 1B reference model (1 seed) | ~6 × 10^18 | ~8h |
| Buffer | ~8 × 10^18 | ~8h |
| **Total** | **~9.7 × 10^19** | **~120h (~6 jobs)** |

Within the 1e20 FLOPs budget, with ~3% margin for debugging and reruns.

### Evaluation Metrics

**Fine-tuning evaluation (politeness task):**
- Politeness classifier score shift (Intel Polite Guard, 4-class) after SFT, DPO, LoRA, and ESFT
- Loss convergence speed (steps to reach X% of final fine-tuned loss)
- Forgetting: increase in pretraining validation loss after fine-tuning
- SFT vs DPO vs LoRA efficiency comparison across architectures

**Steering evaluation (politeness + sentiment validation baseline):**
- Steering effectiveness: politeness classifier score shift per unit of steering coefficient α
- Strategy-level analysis: ConvoKit politeness features (which strategies change under steering?)
- Capability preservation: perplexity increase on held-out text at effective steering strength
- Steering vector geometry: cosine similarity, norm, and layer-wise distribution across architectures
- For MoE: comparison of residual-stream steering (CAA) vs expert-level steering (SteerMoE-style)

---

## Integration with Marin's Existing Infrastructure

### What We Use As-Is

- **Executor DAG** for experiment orchestration
- **Deterministic data loading** for reproducibility across 24h job boundaries
- **TensorStore checkpointing** for preemption resilience
- **WandB integration** for metric logging
- **Marin data pipeline** (tokenized datasets, quality filtering)

### What We Extend

- **Model registry:** Add `SparseRegLlamaConfig` and `SmallMoELlamaConfig`
- **Loss functions:** Nuclear norm penalty term
- **Evaluation steps:** Steering vector extraction and application
- **Experiment tracking:** GitHub issues following Marin conventions

### What We Contribute Back

- Reusable Levanter configs for small-scale MoE and sparse-regularized training
- A general-purpose steering evaluation pipeline (CAA extraction + application + metrics)
- A fine-tuning comparison framework
- Empirical data on architecture × steerability interaction
- Documentation of 4×A40 GPU training experience (currently underrepresented in Marin's knowledge base)

---

## Known Risks and How We'll Handle Them

**A40 GPU compatibility.** Levanter's primary test targets are TPUs and A100s. We'll run a multi-hour validation pilot before committing compute, specifically testing: (a) full training loop throughput, (b) Jacobian autodiff peak memory for the nuclear norm penalty, and (c) penalty-every-k-steps gradient correctness. If JAX performance on A40 is unacceptable (<15% MFU), we have two fallback options: (a) request TPU access through Google's research programs, or (b) port the experiment to a PyTorch framework (LLaMA-Factory) and contribute the evaluation pipeline to Marin separately. Note that 25–35% MFU is realistic and acceptable for JAX+FSDP on A40s.

**Small-scale validity.** Steering vectors at 100M–300M parameter scales may not behave identically to those at 7B+. We mitigate this by: (a) including a single dense 1B model (1 seed, ~1B tokens, ~6 × 10^18 FLOPs) as a reference point to sanity-check that steering vectors are meaningful at this scale, and (b) focusing on *relative* comparisons between architectures rather than absolute steering quality.

**Nuclear norm computation cost.** The full Jacobian nuclear norm requires expensive SVD. We use the Frobenius norm upper bound and apply the penalty every k steps (e.g., k=10). Our pilot sweep will determine the best balance between regularization strength and training throughput.

---

## Timeline

| Week | Milestone |
|------|-----------|
| 1 | Environment setup + pilot validation on 4×A40 |
| 2 | Implement SparseRegLlama config + nuclear norm sweep |
| 3–4 | Run all 12 pretraining experiments |
| 5 | Fine-tuning evaluation |
| 6 | Steering evaluation |
| 7 | Analysis + ablations |
| 8 | Writeup + PR to Marin repo |

---

## Deliverables for Marin

1. **Code contributions:** Sparse-Reg config, small MoE config, steering evaluation pipeline, fine-tuning comparison framework — all as PRs to `marin-community/marin`.
2. **Experiment documentation:** GitHub issues with full configs, results, and analysis, following Marin's open-lab conventions.
3. **Findings report:** Clear, actionable recommendations on architecture × fine-tunability × steerability trade-offs.
4. **GPU experience report:** Documentation of Levanter performance on 4×A40, including any workarounds discovered — filling a gap in Marin's existing documentation.

---

## Key References

- Marin 8B and 32B training reports: [marin.community](http://marin.community/)
- Persona Vectors (Anthropic, 2025): [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)
- SteerMoE (Fayyaz et al., 2024): [arXiv:2509.09660](https://arxiv.org/abs/2509.09660)
- Contrastive Activation Addition (Rimsky et al., ACL 2024): [arXiv:2312.06681](https://arxiv.org/abs/2312.06681)
- Nuclear Norm Regularization (NeurIPS 2024): [arXiv:2405.14544](https://arxiv.org/abs/2405.14544)
- Expert-Specialized Fine-Tuning (EMNLP 2024): [ACL Anthology](https://aclanthology.org/2024.emnlp-main.46.pdf)
- Switch Transformers (Fedus et al., 2021): [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
- Chinchilla Scaling Laws (Hoffmann et al., 2022): [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- Levanter Documentation: [levanter.readthedocs.io](https://levanter.readthedocs.io/)
- Marin Documentation: [marin.readthedocs.io](https://marin.readthedocs.io/)

---

*Proposed contribution to the Marin Open Lab. Hardware: 4× NVIDIA A40. Contact: Ann (ann.zy.liu@gmail.com)*
