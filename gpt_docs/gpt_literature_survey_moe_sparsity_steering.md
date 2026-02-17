# Literature Survey: MoE Difficulty, Alternative Sparsity, and Steering/Fine-tunability (LMs)

Date: 2026-02-13  
Prepared for: exploring *dense vs MoE vs “directly-regularized sparsity/low-rank”* LMs under a steering/fine-tuning lens, with experiments intended to run on the Marin stack.

## 1) What people mean by “MoEs are hard”

In most modern LMs, “MoE” means replacing some feed-forward (MLP/FFN) blocks with **a router + multiple expert FFNs**, where each token is routed to a small number of experts (e.g., top-1 or top-2). This yields **conditional computation**: many parameters exist, but only a subset is active per token.

### The recurring pain points (with pointers)

1) **Systems complexity + lower hardware utilization**
   - Token routing introduces **dispatch/gather** and sometimes **all-to-all communication**, which can reduce model FLOP utilization (MFU) and complicate sharding/parallelism.
   - Systems work explicitly targeting these bottlenecks: **DeepSpeed-MoE** (ZeRO-style support for MoE) and GPU-friendly kernels/packing approaches such as **MegaBlocks**.  
     Sources: DeepSpeed-MoE (Microsoft Research) — https://www.microsoft.com/en-us/research/project/deepspeed/; MegaBlocks — https://github.com/databricks/megablocks

2) **Load balancing + routing pathologies**
   - Without careful regularization, routers can send too many tokens to a small subset of experts (“expert collapse”), forcing token dropping or capacity constraints.
   - A line of work attempts to *change the routing objective* to get better balance (e.g., “expert choice” / “expert selection” variants).  
     Source: “Mixture-of-Experts with Expert Choice Routing” — https://arxiv.org/abs/2202.09368

3) **Optimization brittleness and extra hyperparameters**
   - MoEs introduce extra knobs: capacity factor, router auxiliary losses, expert parallel layout, top-k, dropout, etc. A robust dense config often doesn’t port directly.
   - Classic references that highlight these aspects:  
     - “Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer” — https://research.google/pubs/outrageously-large-neural-networks-the-sparsely-gated-mixture-of-experts-layer/  
     - “Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity” (JMLR) — https://www.jmlr.org/papers/v23/21-0998.html  
     - “GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding” — https://arxiv.org/abs/2006.16668

4) **Serving/ops complexity**
   - Even if per-token compute is sparse, **the full parameter set must often be resident** for low-latency routing, increasing model memory footprint and complicating deployment.
   - Open MoE LMs (e.g., Mixtral) made these trade-offs more visible to practitioners: MoE can reduce per-token FLOPs vs same-parameter dense models, but memory + routing overhead remain.  
     Source: “Mixtral of Experts” — https://arxiv.org/abs/2401.04088

### When MoE is “worth it”

The literature and open model evidence broadly suggest MoE is compelling when:
- you want **higher model capacity** at roughly fixed *active* FLOPs/token, and
- you can absorb the systems complexity (routing, all-to-all, capacity management),
- and you measure success in **tokens-to-quality** rather than just MFU.

Recent scaling work explicitly studies *optimal sparsity* (expert count / active experts) for compute budgets.  
Source: Apple ML Research “Parameters vs. FLOPs: Scaling Laws for Optimal Sparsity for Mixture-of-Experts Language Models” — https://machinelearning.apple.com/research/scaling-laws-optimal-sparsity

## 2) Alternatives to MoE for “architectural sparsity”

It helps to separate goals:
- **Conditional compute / modular computation** (MoE-like): different tokens take different paths.
- **Sparse parameters / sparse activations** (pruning / L0 / L1 / structured sparsity).
- **Low effective rank / low-rank parameterization** (nuclear-norm-type pressure).

These differ in *what becomes sparse*, and what you can exploit for speed on real hardware.

### A) Training-time parameter sparsity (dynamic sparse training)

Dynamic sparse training tries to keep a sparse mask throughout training, often updating which weights are active.
- RigL is a widely cited algorithm for dynamic sparse training.  
  Source: “Rigging the Lottery: Making All Tickets Winners” (RigL) — https://arxiv.org/abs/1911.11134

Practical caveat: unstructured sparsity rarely yields wall-clock speedups without specialized kernels; it can still be scientifically useful for *representation/fine-tuning* questions even if it doesn’t speed up.

### B) Structured sparsity with hardware support (N:M)

On NVIDIA Ampere and later, **2:4 structured sparsity** can be accelerated by Tensor Cores (subject to kernel support and specific layouts).
- NVIDIA structured sparsity overview and guidelines:  
  - https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/  
  - https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#structured-sparsity  
  - https://docs.nvidia.com/cuda/cusparse/index.html#cusparse-generic-spmatmul

This is attractive for “sparsity without MoE,” but **integrating it into pretraining stacks** can be non-trivial (framework support, constraints on sparsity pattern, and whether the stack emits sparse matmuls).

### C) Direct regularization for *sparsity* (L0 / group sparsity / head pruning)

If you want “a dense model that learns to be sparse,” you can impose regularizers during training and later prune.
- L0 regularization / hard-concrete gates:  
  Source: Louizos et al. “Learning Sparse Neural Networks through L0 Regularization” — https://arxiv.org/abs/1712.01312  
  Practical overview (OpenAI blog): https://openai.com/index/learning-sparse-neural-networks-through-l0-regularization/

For Transformers specifically, work like attention-head pruning shows significant redundancy:
- Source: Michel et al. “Are Sixteen Heads Really Better than One?” — https://arxiv.org/abs/1905.10650

### D) Low-rank / nuclear-norm-type pressure (not “sparsity” but compressibility)

Low-rank pressure can be imposed explicitly (factorized layers + regularization) or implicitly.
- A recent result links **weight decay** to *low-rank attention* behavior in Transformers (useful as motivation for “nuclear norm”-style thinking even if you don’t literally compute nuclear norms each step).  
  Source summary: https://www.emergentmind.com/papers/2410.23819

Related (general) nuclear-norm regularization ideas continue to appear (e.g., Jacobian nuclear norm regularization as a training-time stabilizer).  
Source: “Training Neural Networks with Nuclear Norm Regularization of the Jacobian” (NeurIPS 2024) — https://openreview.net/forum?id=3Yw2RrG7js

Practical caveat: **exact nuclear norm penalties are expensive** (SVD-like costs). In practice, low-rank parameterizations (factorized matrices) are the common engineering compromise.

## 3) “Steering” and “fine-tunability”: what to measure and why it may interact with sparsity

Steering spans:
- **Parameter updates**: full fine-tuning, or PEFT (LoRA/adapters/prefix tuning).
- **Activation-space interventions**: adding a direction to hidden states (“activation steering”).
- **Prompt/program steering**: templates, control tokens, tool-use scaffolds.

### Parameter-efficient fine-tuning (PEFT)

LoRA is the canonical baseline for “how fine-tunable is this model with limited trainable params?”  
Source: Hu et al. “LoRA: Low-Rank Adaptation of Large Language Models” — https://arxiv.org/abs/2106.09685

MoE-specific PEFT work exists (e.g., adapters/LoRA variants that respect expert structure):  
Source: “Parameter-Efficient Mixture-of-Experts by Overlapping Experts with Adaptation Layers” (ACL Anthology) — https://aclanthology.org/2023.findings-acl.900/

### Activation steering / representation engineering

These methods probe whether a desired behavior corresponds to **a stable, transferable direction** in representation space.
- Contrastive Activation Addition (CAA):  
  Source: https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/  
- Representation Engineering (RepE):  
  Source: https://arxiv.org/abs/2406.08547

Why this might differ for MoE vs sparse/low-rank models:
- MoE encourages **conditional pathways** and often stronger *specialization* across experts, which could make some steering directions more localized (or brittle if routing shifts).
- Dynamic sparsity / structured pruning could encourage **different inductive biases** (e.g., fewer redundant channels), potentially changing linear separability and “steering vector” behavior.
- Low-rank parameterizations may bias towards **more linear, lower-dimensional feature subspaces**, which can plausibly affect steering strength and interference.

## 4) Scaling laws + compute framing (for your 1e20 FLOPs budget)

Two compute facts are repeatedly used in proposals:

1) Training compute is often approximated as:
   - **FLOPs ≈ 6 × (#params) × (#training tokens)** for dense Transformers (rule of thumb).
   - For MoE, “#params” here should be interpreted as **active parameters per token**, not total parameters.

2) There are established trade-offs in “how many tokens to train vs how big to make the model”:
   - Source: Kaplan et al. “Scaling Laws for Neural Language Models” — https://arxiv.org/abs/2001.08361  
   - Source: Hoffmann et al. “Training Compute-Optimal Large Language Models” (Chinchilla) — https://arxiv.org/abs/2203.15556

These scaling laws don’t directly answer *steering/fine-tunability* questions, but they matter for ensuring you don’t accidentally compare “undertrained vs well-trained” models.

## 5) Open questions most relevant to your proposal

1) **Is MoE more steerable per unit base quality?**
   - If experts are modular, can we steer by updating fewer parts (router-only, subset experts) with less collateral damage?

2) **Does MoE complicate steering because routing changes under fine-tuning?**
   - Fine-tuning can change token-to-expert assignments; that can amplify non-local effects.

3) **Do low-rank or sparsity-regularized dense models have more “linear” controllable subspaces?**
   - If “steering” works by moving along linear directions, low-rank biases could help—or could reduce expressivity.

4) **What matters more: architectural sparsity vs systems reality?**
   - If MoE’s MFU penalty is severe on your hardware, wall-clock-equal comparisons may favor dense even if MoE is tokens-efficient.

---

## References (curated list)

**MoE (core + routing)**
- Shazeer et al. “Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.” https://research.google/pubs/outrageously-large-neural-networks-the-sparsely-gated-mixture-of-experts-layer/  
- Fedus et al. “Switch Transformers” (JMLR). https://www.jmlr.org/papers/v23/21-0998.html  
- Lepikhin et al. “GShard.” https://arxiv.org/abs/2006.16668  
- Zhou et al. “Expert Choice Routing.” https://arxiv.org/abs/2202.09368  
- Puigcerver et al. “From Sparse to Soft Mixtures of Experts.” https://arxiv.org/abs/2308.00951  
- Komatsuzaki et al. “Sparse Upcycling.” https://arxiv.org/abs/2212.05055  
- OLMoE (open MoE LMs). https://github.com/allenai/OLMoE  
- Mistral AI. “Mixtral of Experts.” https://arxiv.org/abs/2401.04088  
- Apple ML Research. “Scaling laws for optimal MoE sparsity.” https://machinelearning.apple.com/research/scaling-laws-optimal-sparsity

**MoE (systems)**
- DeepSpeed-MoE. https://www.microsoft.com/en-us/research/project/deepspeed/  
- MegaBlocks (Databricks). https://github.com/databricks/megablocks  
- MegaBlocks paper (arXiv). https://arxiv.org/abs/2211.15841  

**Sparsity / low-rank**
- Evci et al. “RigL.” https://arxiv.org/abs/1911.11134  
- Louizos et al. “L0 Regularization.” https://arxiv.org/abs/1712.01312  
- OpenAI blog on L0 regularization. https://openai.com/index/learning-sparse-neural-networks-through-l0-regularization/  
- Michel et al. “Are Sixteen Heads Really Better than One?” https://arxiv.org/abs/1905.10650  
- NVIDIA structured sparsity overview. https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/  
- OpenReview (NeurIPS 2024) Jacobian nuclear norm regularization. https://openreview.net/forum?id=3Yw2RrG7js  
- Weight decay & low-rank attention (arXiv). https://arxiv.org/abs/2410.23819  
- EmergentMind summary (same paper). https://www.emergentmind.com/papers/2410.23819

**Steering / fine-tuning**
- Hu et al. “LoRA.” https://arxiv.org/abs/2106.09685  
- Turner et al. “Contrastive Activation Addition.” https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/  
- Zou et al. “Representation Engineering.” https://arxiv.org/abs/2406.08547  

**Compute scaling**
- Kaplan et al. “Scaling Laws for Neural Language Models.” https://arxiv.org/abs/2001.08361  
- Hoffmann et al. “Chinchilla.” https://arxiv.org/abs/2203.15556  
