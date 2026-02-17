# Research Proposal: How Do MoE vs “Directly Sparse/Low-Rank” vs Dense LMs Respond to Steering?

Date: 2026-02-13  
Compute context: 4×A40 GPUs per run; ≤24h uninterrupted training per submission; total budget up to ~1e20 training FLOPs.

## 1) Motivation

Mixture-of-Experts (MoE) LMs are widely viewed as a promising route to scale model capacity without scaling per-token compute proportionally. At the same time, many practitioners report that MoEs are “hard” operationally: routing instability, load balancing, lower MFU, and complicated systems requirements.  

In parallel, there are alternative approaches to “architectural sparsity” that do not use conditional routing—e.g., low-rank parameterizations, direct sparsity regularization (L0/group sparsity), structured sparsity with hardware support, or dynamic sparse training. These approaches may yield different inductive biases that could plausibly change:
- **how easily a pretrained model can be steered**, and
- how much steering causes **interference** with existing capabilities.

Marin’s own MoE-vs-dense experiment notes meaningful MFU penalties and a crossover in wall-clock efficiency around the ~20h mark, highlighting that “the best architecture” can depend on *systems reality* and *training horizon*—exactly what your 24h job limit interacts with.  
Source: https://github.com/marin-community/marin/issues/1183

## 2) Core questions and hypotheses

### Q1: Are MoEs actually harder on your hardware, in practice?
**Hypothesis H1:** On 4×A40s, MoE routing overhead reduces MFU enough that dense models win at short horizons, but MoE catches up at longer horizons (consistent with Marin’s prior report).

### Q2: Conditional computation vs direct regularization: which yields more steerable representations?
**Hypothesis H2:** MoEs yield more modular internal structure (expert specialization), enabling more *localized* steering (router-only or subset-expert updates) with less collateral damage.

### Q3: Does direct low-rank / sparsity regularization change steering geometry?
**Hypothesis H3:** Low-rank parameterizations bias models toward lower-dimensional feature subspaces; activation steering directions become more stable, but peak capability may be lower at equal compute.

## 3) Why this is useful to Marin (deliverable framing)

From Marin’s perspective, the key output is not “which model gets the best loss,” but:
- **Which pretraining choices produce models that are easiest to adapt/steer later**, under realistic fine-tuning budgets.

This complements the existing Marin work that focuses on efficient pretraining comparisons and infra maturity.

## 4) Proposed approach (two-stage, realistic under your constraints)

### Stage 0 (1–2 weeks): establish baselines + measurement
Goal: make sure the pipeline is stable and measurement is credible.
- Run a small dense model end-to-end (pretrain → checkpoint/resume → eval).
- Confirm the local GPU environment setup path and/or Slurm execution is working.

Marin docs for local GPU setup: https://marin.readthedocs.io/en/latest/tutorials/local_gpu.html  
Marin docs for SlurmExecutor: https://marin.readthedocs.io/en/latest/executor/slurm.html  
Marin training config (checkpoint/resume): https://marin.readthedocs.io/en/latest/training_config.html

### Stage 1 (2–4 weeks): pilot comparison at one scale
Train 3 model families with 2 seeds each:
1) Dense baseline
2) Switch-style MoE baseline
3) Low-rank baseline (factorized FFN) as the first “direct alternative”

Evaluate:
- throughput/MFU and routing stats (for MoE),
- base quality (loss/perplexity),
- steering response under a fixed fine-tuning budget.

### Stage 2 (4–8 weeks): confirmatory run at a larger scale or longer horizon
Repeat only the most informative comparisons with:
- larger model size and/or more tokens,
- a richer steering suite,
- and more robust statistics.

## 5) Steering methods to evaluate (minimal set with high scientific value)

### A) Parameter updates (SFT/PEFT)
- LoRA fine-tuning as a standard “fine-tunability” baseline.  
  Source: https://arxiv.org/abs/2106.09685
- For MoE: router-only, subset-expert, and expert-only LoRA variants (to test modular steering).

Marin default steps include SFT scaffolding (e.g., `default_sft`).  
Source: https://marin.readthedocs.io/en/latest/executor/steps.html

### B) Activation steering (inference-time)
- Contrastive Activation Addition (CAA) to test whether behavior directions are stable without overwriting knowledge.  
  Source: https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/

## 6) Evaluation plan (what “success” looks like)

You will produce:
- **Pretraining comparison plots**: loss vs tokens, loss vs wall-clock, MFU vs time.
- **Steering efficiency curves**: examples-to-target and steps-to-target, with error bars across seeds.
- **Interference analysis**: change in general evals vs steering strength.
- For MoE: **routing change analysis** pre/post steering (expert usage distribution shifts).

Small-model-friendly tasks: style steering, refusal/safety policy steering, domain steering, sentiment/toxicity steering.

## 7) Risk management

Main risks:
- MoE training instability or poor utilization on GPUs.
- Confounded comparisons due to different base quality.
- Steering tasks too hard for small models.

Mitigations:
- Start from configs already validated by Marin’s MoE experiments (even if scaled down).
- Compare models at **iso-quality checkpoints** (match validation loss) when judging steering.
- Choose steering tasks where even modest-sized models show measurable deltas.

## 8) Expected contributions

1) A clear, quantified picture of “how hard MoE is” on 4×A40s in Marin (MFU, stability, crossover points).
2) A first set of empirical results on **fine-tunability differences** between dense/MoE/low-rank models under controlled budgets.
3) Practical guidance for Marin users: which architecture choices are best if downstream steering/fine-tuning matters.

## 9) Key references (starting set)

- Marin MoE-vs-dense issue: https://github.com/marin-community/marin/issues/1183  
- Marin MoE code/docs overview: https://deepwiki.com/marin-community/marin/5.6-mixture-of-experts  
- Switch Transformers (JMLR): https://www.jmlr.org/papers/v23/21-0998.html  
- LoRA: https://arxiv.org/abs/2106.09685  
- Contrastive Activation Addition: https://www.microsoft.com/en-us/research/publication/contrastive-activation-addition-steering-language-model-behavior-without-overwriting-knowledge/  

