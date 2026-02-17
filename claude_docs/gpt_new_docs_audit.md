# Independent Audit of `gpt_new_docs/`

Reviewer: Claude (at Ann's request)
Date: 2026-02-13
Scope: Six documents providing an alternative literature survey, research proposal, experiment design, Marin infrastructure analysis, and politeness data survey.

---

## Overall Assessment

This is a strong set of documents with a noticeably different temperament than the claude_docs set. Where the claude_docs proposals lean toward comprehensive coverage and academic framing, these documents are more operationally minded — they read like notes from someone who has actually run distributed training jobs and knows where things break. Several design choices here are genuinely better than those in the claude_docs proposals.

That said, there are substantive gaps, a few factual concerns, and places where the operational focus comes at the cost of scientific precision.

---

## Document-by-Document Evaluation

### 01: Independent Findings and Source Survey

**Strengths:**

The five executive findings (lines 8–21) are admirably crisp and well-calibrated. Finding #2 — "the difficulty is conditional, not absolute" — is an important nuance that the claude_docs proposals somewhat underemphasize. Finding #4 — "systems reality is the first-order constraint" — correctly identifies that on 4×A40, wall-clock overhead from MoE routing/communication will dominate theoretical FLOP parity, which the claude_docs proposals acknowledge but don't foreground as strongly.

The Marin issue citations are more specific and actionable than what we compiled. Issue #1183 (MoE vs dense wall-clock crossover), #764 (optimizer epsilon sensitivity), and #935 (z-loss phase dependence) are concrete operational findings that directly inform experiment design. The code-path index (lines 86–109) pointing to exact files like `custom_mixtral.py` and `simple_train_config.py` is practically useful in a way that high-level descriptions of "Levanter's config system" are not.

**Weaknesses:**

The literature coverage is thinner on the steering side. The CAA citation (line 39) references Microsoft's publication page rather than the actual paper (Rimsky et al., arXiv:2312.06681), and there is no mention of Anthropic's Persona Vectors paper (arXiv:2507.21509), which is directly relevant to the steering methodology. The Scarvelis & Solomon nuclear norm paper (NeurIPS 2024) is cited by OpenReview link but not described in any detail — no discussion of the compositional Frobenius decomposition, computational cost, or what exactly is regularized (Jacobian vs weights). This matters because the "tractable surrogate" referenced in the experiment design (doc 03, line 79) is left undefined.

The DES-MoE citation (arXiv:2502.20380) should be verified — a February 2025 arXiv paper on MoE continual fine-tuning is plausible but I was not able to confirm it exists independently.

**Missing entirely:**
- No mention of the Endogenous Resistance to Activation Steering paper (arXiv:2602.06941), which directly addresses whether small models are steerable
- No discussion of PoliteRewrite (10K human pairs) or GYAFC (110K formality pairs) as fine-tuning data sources (these appear only in doc 05)
- No coverage of DPO as a fine-tuning method

---

### 02: Research Proposal

**Strengths:**

RQ4 ("Do conclusions change under iso-active-FLOP vs iso-wall-clock comparisons?") is excellent. This is absent from the claude_docs proposals, which define iso-active-param and iso-training-FLOP groups but don't explicitly frame the wall-clock dimension as a research question in its own right. On 4×A40 hardware where MoE overhead is significant, this is arguably the most practically important question for Marin.

The pre-registered hypotheses (H1–H3, lines 37–39) are well-formulated and falsifiable. H2 ("Direct-regularization sparse models will be easier to stabilize than MoE but may trade off top-end quality headroom") is a more honest framing than "nuclear norm regularization is an alternative to MoE" — it acknowledges the possibility that the Sparse-Reg model could be strictly worse.

The decision criteria (lines 61–65) — Control Efficiency, Control Robustness, Operational Practicality — provide a clear evaluation framework that the claude_docs proposals lack. The claude_docs proposals describe what metrics to measure but don't specify how to weigh them against each other when making a recommendation.

**Weaknesses:**

The proposal is very lean — under 100 lines of content. It reads more like an extended abstract than a full proposal. There is no related work section, no discussion of how this work relates to the broader MoE/sparsity/steering literature, and no formal experimental protocol for the fine-tuning or steering evaluations. An academic advisor would likely ask for substantially more detail.

The budget figure "~9.96e19" on line 57 references the execution spec (doc 03) but the throughput range "210-90 TF/s" is oddly reversed (should be low-to-high). More importantly, 90 TF/s effective on 4×A40 implies ~15% MFU (90/600), which is pessimistic. If actual MFU is this low, the campaign would take 13 job blocks — roughly 2 weeks of continuous cluster access with zero debugging time. This deserves more discussion.

**Compared to claude_docs:** The claude_docs academic proposal is more complete as a formal document (related work, references, timeline). But this proposal's RQ4 and decision criteria framework are substantive additions worth adopting.

---

### 03: Experiment Design

**Strengths:**

This is the strongest document in the set. Several design choices are superior to the claude_docs proposals:

1. **Marin-native model geometries.** Using `llama_150m` (6 layers, d=512, d_ff=1792) and `llama_300m` (12 layers, d=768, d_ff=2688) directly from Marin's codebase is much better than our ad-hoc "~100M" and "~300M" targets. These are tested configurations with known training behavior — using them eliminates a major source of debugging risk.

2. **Explicit MoE FFN matching arithmetic** (lines 48–64). The formula `d_ff_expert = d_ff_dense / top_k` for active-compute matching is clearly stated and correct. The claude_docs proposals discuss the matching principle but never pin down the exact expert FFN dimension.

3. **Group 2 as iso-wall-clock, not iso-FLOP.** This is arguably more useful than our iso-training-FLOP group. Rather than trying to estimate MoE overhead theoretically and size a dense baseline to match (which requires a pilot and is inherently noisy), they simply save checkpoints at fixed wall-clock intervals and compare. This requires zero additional training runs — Group 2 is a pure analysis layer on top of Group 1 runs. Brilliant operational economy.

4. **Stage gates** (lines 253–267). Gate A (pilot: no NaNs, stable router, checkpoint works), Gate B (comparable PPL trends), Gate C (adaptation signals above noise floor) with explicit go/no-go criteria and matrix-reduction fallbacks. The claude_docs proposals treat the pilot as a throughput measurement; this treats it as a proper risk-gate.

5. **Router telemetry as first-class metrics** (line 54). Expert load variance, router entropy, dropped-token rate, and routing shift after SFT. The claude_docs proposals mention expert activation analysis but don't specify these concrete metrics.

6. **Architecture-aware fine-tuning** (lines 199–218). Router-only and subset-expert updates for MoE, FFN-only updates for Sparse-Reg. The claude_docs proposals list SFT/DPO/LoRA/ESFT but don't consider Sparse-Reg-specific fine-tuning variants.

7. **Wider α sweep for steering** ({-3,-2,-1,0,1,2,3} vs our {-2,-1,0,1,2}). The wider range is useful for characterizing the full steering response curve.

**Weaknesses:**

1. **Token budgets are generous.** 150M × 6B tokens = 5.4e18 per run. The Chinchilla-optimal ratio is D ≈ 20N, so 6B tokens for 150M params (40× over-count) is fine, but 300M × 4B tokens = 13.3× is slightly under Chinchilla (would want ~6B tokens). This is a minor point — the budget constraint forces this tradeoff — but worth noting that the 300M models will be somewhat undertrained.

2. **Sparse-Reg regularizer is left as a "tractable surrogate" without implementation detail.** Line 79 says `R_nn = tractable surrogate of FFN Jacobian nuclear norm (per NeurIPS 2024 idea), computed periodically` but never specifies which approximation (compositional Frobenius? Hutchinson? power iteration?). The `apply_every_k_steps in {8, 16}` suggestion (line 83) with `subset layers: every 4th layer in pilot` (line 84) suggests they expect the regularizer to be expensive — but with the compositional Frobenius approach, the overhead is <1% and can be applied every step to every layer. This section needs the analysis from our nuclear_norm_options.md.

3. **No DPO.** The fine-tuning study (§7) lists Full SFT, LoRA SFT, and architecture-aware SFT, but not DPO. Given that the politeness data survey (doc 05) doesn't mention DPO either, this is at least internally consistent — but it's a meaningful omission for an alignment-focused study. DPO is now standard in the field and PoliteRewrite provides natural preference pairs.

4. **The fine-tuning task specification is vague.** Line 215–218 lists "one safety/refusal set, one style/politeness set, one domain adaptation set (e.g., code vs general)" — three separate tasks. This contradicts the stated goal of focusing on politeness and adds experimental complexity. At 100M–300M scale, running three SFT tasks × three methods × 12 models × 2 seeds is likely to exhaust the adaptation budget quickly.

5. **Statistical plan is thin.** "Minimum 2 seeds" and "bootstrap CIs on prompt-level metrics" (lines 249–251) are appropriate, but there's no power analysis. With only 2 seeds, can you actually detect a meaningful difference between architectures? At these model scales, run-to-run variance can be substantial.

6. **Throughput estimate range is very wide.** 90–210 TF/s spans a 2.3× range. The lower bound (90 TF/s ≈ 15% MFU) would make the campaign take 13 job blocks (2+ weeks), while the upper bound (210 TF/s ≈ 35% MFU) gives a comfortable 6 blocks. The pilot should resolve this, but it's a real risk that the campaign is infeasible at the low end of the range.

---

### 04: Marin Code and Issue Infra Notes

**Strengths:**

This is the most practically valuable document in the entire set (across both gpt_new_docs and claude_docs). It provides something no other document does: a concrete map from "things we need to do" to "files we need to modify."

The extraction of specific config fields (`initialize_from_checkpoint_path`, `reset_data_loader_on_init`, `per_device_parallelism`) and their implications for 24h-requeue workflows is immediately actionable. The `MixtralConfig` field list (`n_routed_experts`, `num_experts_per_tok`, `lbl_coef`, `rzl_coef`, `use_gmm`) directly informs what you need to set for the MoE runs.

The Chinchilla-style token budgeting convention `total_tokens = 20 * params` from the optimizer sweep scripts is a useful empirical anchor.

**Weaknesses:**

The checkpointer default `save_interval=timedelta(minutes=10)` (line 22) may be too frequent for A40 training — each checkpoint write on 4 GPUs may take 30–60 seconds, creating non-trivial overhead if the model is small enough to train quickly. The experiment design (doc 03) recommends 60–90 minute intervals, which is more appropriate but contradicts this default.

No discussion of how to add a custom loss function (the nuclear norm regularizer) to the training loop. The `default_train` wrapper wires `SimpleTrainConfig` into `TrainLmConfig`, but there's no indication of where to inject a custom penalty term. This is a critical implementation question for the Sparse-Reg condition.

---

### 05: Politeness Data Survey

**Strengths:**

The "data-engineering problem" framing (line 8) is exactly right. The recommendation to use small real corpora for calibration and synthetic data for scale, with dual evaluation (classifier + strategy features), is sound methodology.

The Intel Polite Guard SDG pipeline pointer (lines 99–112) is a concrete resource that the claude_docs alignment doc doesn't mention — having an existing synthetic data generation pipeline with prompt templates and filtering code is practically valuable.

The fallback recommendation (toxicity/civility rather than sentiment) is well-argued for alignment relevance. The claude_docs alignment doc recommends sentiment as the alternative, which is more conservative (better small-model evidence) but less alignment-relevant.

The conditional guardrail (line 168) — "if pilot cannot reach stable cross-domain politeness shifts, switch to toxicity" — is a practical stop/go criterion that the claude_docs alignment doc lacks.

**Weaknesses:**

Several significant data sources are missing:
- **PoliteRewrite** (arXiv:2212.10190): 10K human-validated polite/impolite sentence pairs. This is arguably the single most useful fine-tuning resource for politeness, and it's absent.
- **GYAFC** (Rao & Tetreault, 2018): 110K informal/formal parallel pairs. Closely related to politeness and useful as supplementary training data.
- **Enron Email Politeness Dataset** (Madaan et al., 2020): 1.39M automatically labeled sentences. The largest available politeness dataset.

The evaluation section recommends 300–600 benchmark prompts (line 138) but doesn't specify how to construct the contrastive pairs needed for CAA steering vector extraction. The claude_docs alignment doc provides a concrete protocol (100 pairs, hand-crafted using the Stanford taxonomy + LLM-generated + classifier-validated).

No discussion of DPO preference pair construction. The paired data from PoliteRewrite (polite = chosen, impolite = rejected) is a natural fit that neither this doc nor the corresponding proposal mentions.

---

## Cross-Document Consistency

The gpt_new_docs set is generally more consistent than the claude_docs set was before our cleanup, likely because a single author produced all five documents in one session. However, there are a few issues:

1. **Fine-tuning task scope.** Doc 02 (proposal) focuses on "politeness" as the key task. Doc 03 (experiment design, line 215–218) lists three separate tasks (safety/refusal, style/politeness, domain adaptation). Doc 05 focuses exclusively on politeness. The three-task design in doc 03 contradicts the single-task focus elsewhere.

2. **Model scale naming.** The documents consistently use "150M/300M" (matching Marin presets), which is good internal consistency. But this differs from the claude_docs "100M/300M" convention. If both sets are used together, this creates confusion.

3. **Regularizer specification.** Doc 03 says "tractable surrogate of FFN Jacobian nuclear norm" (line 79). Doc 01 just cites the OpenReview link. Doc 02 says "dense backbone + direct regularization." None of the documents specify which computational approach to use or how expensive it is.

---

## What gpt_new_docs Does Better Than claude_docs

1. **Marin-native configs.** Using actual `llama_150m` and `llama_300m` geometries rather than round-number parameter targets.
2. **Iso-wall-clock as a zero-cost analysis group.** Much more practical than our iso-training-FLOP group that requires 4 additional training runs.
3. **Stage gates with explicit go/no-go criteria.** Our proposals have risks-and-mitigations but no formal stop/go framework.
4. **Router telemetry as first-class metrics.** We mention it; they specify exact metrics.
5. **Architecture-aware fine-tuning variants.** Router-only updates (MoE) and FFN-only updates (Sparse-Reg) are novel fine-tuning conditions we didn't consider.
6. **Code-level Marin integration map.** Exact file paths and config fields vs our high-level descriptions.
7. **Operational realism.** Checkpoint frequency, requeue patterns, throughput uncertainty ranges — these reflect someone who has debugged real training runs.

## What claude_docs Does Better Than gpt_new_docs

1. **Literature depth.** Broader coverage of steering methods (Persona Vectors, FGAA, SteerMoE), MoE difficulties (routing collapse, catastrophic forgetting), and alternative sparsity (2:4 structured, sparse attention).
2. **Nuclear norm implementation detail.** The nuclear_norm_options.md document provides a complete catalog of approaches with complexity analysis and ranked recommendations — entirely absent from gpt_new_docs.
3. **DPO as a fine-tuning method.** Present in claude_docs proposals, absent from gpt_new_docs.
4. **MoE parameter arithmetic.** Explicit total/active ratio derivation (3.0–3.6×) with GQA factored in.
5. **Politeness data completeness.** PoliteRewrite, GYAFC, and Enron datasets are covered in the claude_docs alignment doc but missing from gpt_new_docs doc 05.
6. **CAA contrastive pair construction protocol.** Concrete methodology (Stanford taxonomy → hand-craft + LLM-generate → classifier-validate → 80/20 split) vs gpt_new_docs' vague "≥64 pairs/behavior."
7. **Formal proposal structure.** Related work, references, timeline — suitable for academic review.

---

## Recommendations

If combining the best of both sets into a final proposal:

1. **Adopt the gpt_new_docs experiment design as the structural backbone** — Marin-native configs, iso-wall-clock Group 2, stage gates, router telemetry. These are operationally superior.
2. **Adopt the claude_docs literature coverage and nuclear norm analysis** — the research framing, related work, and implementation detail are more complete.
3. **Adopt the claude_docs alignment task data** — PoliteRewrite, GYAFC, Enron, DPO pairs. Merge with gpt_new_docs' Intel Polite Guard SDG pipeline pointer.
4. **Resolve the model scale naming** — use 150M/300M (Marin-native) rather than 100M/300M.
5. **Cut the three-task fine-tuning design** from gpt_new_docs doc 03 — focus on politeness only, per the user's stated preference.
6. **Add DPO** to the fine-tuning methods in both proposal versions.
7. **Specify the nuclear norm implementation** — compositional Frobenius (Rank 1 from nuclear_norm_options.md) as the primary approach, applied every step.
