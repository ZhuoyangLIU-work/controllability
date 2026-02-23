# Research Proposal v2: MoE vs. Dense Post-Training — Politeness and Personalized Recommendation

## 0. Hardware Constraint

All experiments target a single SLURM node:

| Resource | Spec |
|----------|------|
| GPUs | 4 × NVIDIA A40 (48 GB VRAM each, 192 GB total) |
| CPU | 64 logical cores |
| RAM | 250 GB system memory |
| Storage | Assumed ≥1 TB scratch |

Qwen3-30B-A3B at 4-bit QLoRA requires ~17.5 GB VRAM (Unsloth benchmarks). Each run fits on one A40; we run 4 seeds or 4 configs in parallel.

---

## 1. Motivation

The community claims MoE models are harder to post-train than dense models, but no controlled study isolates this effect within a single model family. We propose a tightly scoped experiment: post-train matched Qwen3 dense and MoE base models on **two tasks** — **politeness** (a narrow behavioral axis) and **personalized recommendation** (a downstream capability requiring user-preference modeling) — using SFT, DPO, and activation steering.

**Why two tasks.** A single behavioral axis risks being too narrow to draw general conclusions. Politeness is a *style* dimension (how the model says things); recommendation is a *capability* dimension (what the model knows about user preferences). If MoE post-training is harder, the difficulty should manifest differently across these axes — politeness may trigger routing collapse on narrow style data, while recommendation may stress the model's ability to internalize new factual user-item associations. Conversely, if MoE handles both fine, that's strong evidence against the claim.

**Why politeness.** (1) Well-defined, with established datasets and classifiers (Enron 1.39M sentences, PoliteRewrite 10K pairs, Intel Polite Guard, ConvoKit). (2) Narrow enough to trigger the known MoE overfitting failure mode (Shen et al., ICLR 2024). (3) Natural contrastive structure for DPO and CAA. (4) Directly builds on our prior data inventory (see `alignment_task_and_data.md`).

**Why personalized recommendation.** (1) Active research frontier with established LLM adaptation methods (TALLRec, InstructRec, P5). (2) Tests a fundamentally different kind of post-training — injecting collaborative filtering knowledge rather than stylistic preferences. (3) Requires the model to memorize user-item associations, stressing generalization vs. memorization trade-offs that differ between MoE and dense. (4) Builds on our prior RecSys survey (see `LLM_Personalized_Recommendation_Literature_Survey.md`).

### 1.1 Operationalizing "Harder to Post-Train"

MoE post-training is "harder" if, under controlled conditions, we observe any of:

- **Lower ceiling:** Best achievable performance after hyperparameter optimization is worse for MoE.
- **Higher variance:** MoE outcomes are more sensitive to hyperparameter choices.
- **Instability:** More loss spikes, routing entropy collapse, or gradient norm explosions.
- **Faster overfitting:** Earlier divergence of training vs. validation loss.
- **Larger alignment tax:** More degradation on general benchmarks to achieve the same task performance.
- **Steering fragility:** Weaker or noisier behavioral shift from activation interventions.

Evidence on *any* axis constitutes a meaningful finding. The absence of differences across *all* axes would constitute evidence against the claim.

---

## 2. Research Questions

**RQ1 (SFT — Politeness):** Does SFT on politeness data cause more overfitting or routing collapse in the MoE model than in the matched dense model?

**RQ2 (SFT — Recommendation):** Does instruction-tuning for personalized recommendation (TALLRec-style) yield worse or more brittle results on MoE?

**RQ3 (DPO):** Is DPO on politeness preference pairs less effective or less stable for MoE?

**RQ4 (Steering):** Are contrastive activation addition (CAA) steering vectors for politeness less effective on MoE models, and does expert-level steering (SteerMoE-style) outperform CAA on MoE?

**RQ5 (Optimizer):** Does the optimizer choice (AdamW vs. Muon) interact with architecture? Specifically, does Muon's higher SVD entropy in router weights mitigate MoE routing collapse during fine-tuning, potentially closing any MoE–dense post-training gap observed under AdamW?

**RQ6 (Diagnostics):** What mechanistic differences (routing entropy, expert utilization, gradient norms) explain any observed gaps, and do they differ between the politeness and recommendation tasks, and between AdamW and Muon?

---

## 3. Model Selection

| Role | Model | Active Params | Total Params | Notes |
|------|-------|---------------|-------------|-------|
| **Dense-small** | Qwen3-4B-Base | 4B | 4B | Closest active-param match to MoE (33% gap) |
| **MoE** | Qwen3-30B-A3B-Base | 3B | 30B | 128 experts, top-8 routing, GQA (32 Q / 4 KV heads) |
| **Dense-large** | Qwen3-8B-Base | 8B | 8B | **Mandatory.** Brackets the MoE from above (~2.7× active params). |
| **Tertiary (optional)** | OLMoE-1B-7B + OLMo-1B | 1.3B / 1B | 6.9B / 1B | Unquantized fp16 ablation; eliminates QLoRA confound. Different family (Allen AI). |

**Why these models.** Qwen3-4B (4B active) and Qwen3-30B-A3B (3B active) have comparable but not identical active parameter counts — a **33% gap** that we do not downplay. This mismatch is inherent: no Qwen3-3B dense model exists. To bracket this gap, Qwen3-8B (8B active) is **mandatory, not optional** — it provides an upper bound where the dense model has ~2.7× the MoE's active compute. If the MoE still underperforms the 8B dense on post-training, the case for inherent MoE difficulty is strong; if the MoE falls between 4B and 8B, the active-param gap is the likely explanation.

All Qwen3 models share the same tokenizer, training data mix, and pipeline (arXiv:2505.09388). We use **base** (non-instruct) checkpoints to avoid conflating pre-existing post-training quality with our treatments.

**OLMoE as tertiary pair.** The reviewer feedback correctly identified that QLoRA quantization may interact asymmetrically with MoE vs. dense (quantizing 30B params is more aggressive than quantizing 4B). OLMoE-1B-7B (6.9B total, 1.3B active) and OLMo-1B (1B) both fit on a single A40 in **fp16 without quantization**, eliminating this confound entirely. The trade-off: OLMoE and OLMo were trained on partially different data mixes (OLMoE-Mix vs. Dolma), so this pair is less controlled than Qwen3 but provides a quantization-free cross-check. We include it as a Phase 5 extension if the Qwen3 results suggest quantization is a factor.

**Memory budget per run (QLoRA 4-bit NF4 + paged AdamW/Muon 8-bit + gradient checkpointing):**

| Model | Weights (4-bit) | LoRA + Optim + Activations | Total | Fits 1×A40? |
|-------|-----------------|---------------------------|-------|-------------|
| Qwen3-4B | ~2 GB | ~9 GB | ~11 GB | Yes (37 GB free) |
| Qwen3-30B-A3B | ~15 GB | ~18 GB | ~33 GB | Yes (15 GB free) |
| Qwen3-8B | ~4 GB | ~12 GB | ~16 GB | Yes (32 GB free) |
| OLMoE-1B-7B (fp16) | ~14 GB | ~6 GB | ~20 GB | Yes (28 GB free) |
| OLMo-1B (fp16) | ~2 GB | ~4 GB | ~6 GB | Yes (42 GB free) |

**We run 4 seeds/configs in parallel across the 4 GPUs**, maximizing wall-clock efficiency.

---

## 4. Data

### 4.1 Politeness Data

We leverage datasets inventoried in `alignment_task_and_data.md`. **Availability verified February 2026:**

| Dataset | Size | Format | Verified Available? | Access |
|---------|------|--------|-------------------|--------|
| Enron Email Politeness | 1.39M sentences | TSV, scores 0–1 | **Yes** | [GitHub zip](https://github.com/tag-and-generate/politeness-dataset) |
| Intel Polite Guard | 100K synthetic + 200 real | 4-class labels | **Yes** | `load_dataset("Intel/polite-guard")`, Apache-2.0 |
| Stanford Politeness Corpus | ~10K requests | Annotated utterances | **Yes** | `pip install convokit`, CC BY 4.0 |
| GYAFC (formality) | 110K pairs | Informal→formal | **Gated** (email request) | `gyafc.dataset@gmail.com` |
| PoliteRewrite | 10K+100K pairs | Impolite→polite | **Not released** | Paper promised "soon" in 2022; no public link exists |

**PoliteRewrite is unavailable.** We design the pipeline without it.

**For SFT:**
- **Enron Email Politeness Dataset** (Madaan et al., ACL 2020): 1.39M sentences with continuous politeness scores (0–1). Subsample ~10K sentences with score > 0.7 as polite response targets. Format: "Respond politely to the following: [prompt derived from context]" → [high-politeness sentence].
- **Intel Polite Guard training split** (~80K examples): Use the "Polite" class examples as additional SFT targets. These are customer-service-style interactions — a different domain from Enron's corporate email, providing diversity.

**For DPO:**
- **Enron-derived preference pairs:** From the 1.39M corpus, pair high-score (>0.7) and low-score (<0.3) sentences on similar topics using embedding similarity (e.g., sentence-transformers cosine matching). Discard pairs where topic similarity < 0.6. Target: ~5K–10K preference pairs (chosen=high-politeness, rejected=low-politeness).
- **Intel Polite Guard-derived pairs:** Pair "Polite" examples (chosen) with "Impolite" examples (rejected) from the same customer-service domain. Target: ~5K pairs.
- **Validation:** Score all pairs with Intel Polite Guard model; discard any where chosen scores ≤ rejected.

**For CAA steering:**
- 100 contrastive prompt pairs constructed from the Stanford Politeness Corpus taxonomy (indirection, deference, gratitude, hedging, greetings). 30 hand-crafted + 70 LLM-generated, validated with Intel Polite Guard classifier.

**For evaluation:**
- **Intel Polite Guard model** (BERT-based, 92.4% accuracy, 4-class: Polite/Somewhat Polite/Neutral/Impolite) — primary automated scorer.
- **ConvoKit Politeness Strategies** — fine-grained feature-level analysis (which strategies change: hedging, gratitude, deference, etc.).
- 200 held-out evaluation prompts spanning requests, opinions, instructions, questions.

**Contingency:** If GYAFC access is granted (email turnaround typically 1–2 weeks), the 110K informal→formal pairs provide a supplementary formality-transfer signal closely related to politeness.

### 4.2 Personalized Recommendation Data

Following the TALLRec paradigm (Bao et al., RecSys 2023), we frame recommendation as instruction-following:

**Dataset: Amazon Reviews (Movies & TV subset)**
- Widely used in LLM4Rec literature; standard train/val/test splits available.
- Format each example as an instruction:
  ```
  User has previously enjoyed: [item_1], [item_2], ..., [item_k].
  Based on these preferences, would the user enjoy "[candidate_item]"?
  Answer: Yes/No
  ```
- Following TALLRec: use item titles (natural language) as identifiers — no learned embeddings or vocabulary extension needed.
- Training set: ~10K instruction examples (subsampled for compute budget).
- Held-out: 1K examples for evaluation.

**Why this framing works for our study:**
- It's a *narrow, single-domain* fine-tuning task — exactly the regime where MoE models are known to struggle.
- It requires memorizing user-item association patterns, which may interact differently with MoE routing than stylistic fine-tuning.
- The binary (Yes/No) output makes evaluation unambiguous: accuracy, precision, recall, F1.
- TALLRec showed this works with LoRA on LLaMA-7B with <100 training samples on a single RTX 3090 — well within our compute budget.

**For evaluation:**
- **Recommendation accuracy** on held-out set (accuracy, precision, recall, F1).
- **Alignment tax:** Same general benchmarks as politeness (MMLU, ARC, HellaSwag, perplexity).
- **Cold-start robustness:** Performance on users with ≤5 interactions vs. users with ≥20 interactions.

### 4.3 Sentiment Data (Sanity Check)

Per our prior discussion, include **sentiment** as a validation baseline for CAA steering. 100 contrastive pairs (positive vs. negative opinion prompts). If steering fails on sentiment, the infrastructure is broken, not the research question.

---

## 5. Experiments

### Experiment 1: SFT on Politeness

Fine-tune both models on the Enron high-politeness subsample (~10K) + Intel Polite Guard "Polite" examples.

**Shared hyperparameters:**
- QLoRA: 4-bit NF4, LoRA r=16, α=32, dropout=0.05
- Gradient checkpointing enabled
- Effective batch size: 16 (batch 4 × grad accum 4)
- Max sequence length: 2048
- Epochs ∈ {1, 3, 5}
- Learning rate ∈ {1e-5, 5e-5}

**Optimizer (ablation):**
- **AdamW** (paged 8-bit via bitsandbytes) — the baseline. Qwen3 was pretrained with AdamW, so this is the "matched" optimizer and the community default for QLoRA fine-tuning.
- **Muon** (hybrid: Muon for 2D weight matrices, AdamW for 1D params like LayerNorm/biases) — the Moonlight paper (Liu et al., 2025) trained a 3B/16B MoE with Muon and found that SVD entropy of Muon-trained weights is higher than AdamW across all weight matrices, with the **largest gap in router weights**. Higher SVD entropy in the router means more expressive routing — exactly the property that could mitigate routing collapse during fine-tuning. If MoE models appear "harder to post-train" under AdamW but not under Muon, the real finding is about optimizer–architecture interaction, not inherent MoE difficulty.
- **Riemannion** (optional, for LoRA adapters only) — the Riemannian generalization of Muon for low-rank adapters (Haikal et al., 2025), which optimizes LoRA factors directly on the fixed-rank manifold. Shows consistent convergence speed improvements over standard LoRA+AdamW. We include this as a third arm if the AdamW vs. Muon comparison yields a significant difference.

**Caveat on optimizer mismatch:** MuonAll (arXiv:2511.06086) found that models pretrained with one optimizer may fine-tune best with the same optimizer. Since Qwen3 was pretrained with AdamW, Muon fine-tuning introduces a potential confound. We address this by (a) reporting both optimizers and (b) checking whether Muon's advantage (if any) is MoE-specific or architecture-general — if Muon also helps dense models equally, the finding is about optimizer choice, not MoE.

**LoRA targets (ablation):**
- Dense: q, k, v, o projections + MLP (up/down/gate)
- MoE Arm A: q, k, v, o projections only (experts frozen)
- MoE Arm B: q, k, v, o + top-K activated expert FFNs (identified via profiling pass)

**MoE router configurations:**
- R1: Router frozen
- R2: Router unfrozen
- R3: Staged — unfrozen first half, frozen second half

**Auxiliary load-balancing loss:** coefficient ∈ {0.0, 0.01}

**Total SFT configurations:**
- Dense: 2 optimizers × 2 LR × 3 epochs = 12 configs
- MoE: 2 optimizers × 2 LR × 3 epochs × 2 LoRA targets × 3 router configs × 2 aux loss = 144 configs

Each run with 3 seeds. Dense: 36 runs. MoE: 432 runs. Each MoE run takes ~15–20 min on ~10K examples with QLoRA. Dense runs ~20 min. **Still feasible** — the optimizer swap is a one-line change per run, adding no per-run overhead (Muon's wall-clock cost is comparable to AdamW for fine-tuning at this scale per MuonAll findings).

### Experiment 2: SFT on Personalized Recommendation

Fine-tune both models on the 10K Amazon Reviews instruction set (TALLRec-style).

**Same QLoRA config as Experiment 1.** Same LoRA target ablation and router configuration sweep for MoE.

**Additional consideration:** Recommendation SFT uses shorter sequences (item lists + Yes/No) than politeness (full rewriting). We set max_seq_len=512 for this experiment, which speeds up each run by ~3×.

**Total configurations:** Same structure as Experiment 1. Dense: 36 runs. MoE: 432 runs. Each run ~5–7 min (shorter sequences). **Easily feasible.**

### Experiment 3: DPO on Politeness Preferences

Starting from the best SFT checkpoint (selected by validation politeness score):

**Protocol:**
- DPO with β ∈ {0.1, 0.3, 0.5}
- Preference data: ~10K Enron-derived pairs + ~5K Intel Polite Guard-derived pairs (see §4.1)
- Same QLoRA config as SFT
- 1 epoch
- Learning rate: 5e-6

**Configurations:**
- Dense: 3 β values × 3 seeds = 9 runs
- MoE: 3 β values × best 3 SFT configs × 3 seeds = 27 runs

### Experiment 4: Activation Steering for Politeness

No training — inference only.

**Structural caveat on CAA across architectures.** In a dense model, the residual stream at each layer integrates *all* FFN computation. In an MoE model, it integrates only the top-K experts' outputs — a fundamentally different computational object. Adding a steering vector to the residual stream therefore intervenes on structurally different aggregations. We do not claim CAA is an "apples-to-apples" comparison across architectures; rather, we test whether the *same* intervention technique (residual stream addition) produces comparable behavioral shifts despite the architectural difference. Method 2 (expert de/activation) provides an MoE-native steering approach for direct comparison.

**Method 1: Contrastive Activation Addition (CAA)**
1. Feed 100 contrastive prompt pairs through each model (base, post-SFT, post-DPO checkpoints)
2. Extract residual stream activations at each layer
3. Compute mean difference vector (polite − impolite) per layer
4. At inference on 200 held-out prompts, add steering vector with coefficient α ∈ {0.5, 1.0, 2.0, 5.0}
5. Measure: Intel Polite Guard score shift, ConvoKit strategy changes, perplexity change

**Method 2: Expert (De)Activation (MoE only)**
1. Profile which experts activate differentially on polite vs. impolite completions
2. Identify the top-5 "politeness-linked" and top-5 "impoliteness-linked" experts per layer
3. At inference, boost/suppress these experts by scaling their gating weights
4. Compare effectiveness against CAA applied to the same MoE model

**Method 3: Sentiment CAA (sanity check)**
- Same as Method 1 but using sentiment contrastive pairs. Validates the steering pipeline independently of politeness.

**Interpretation framework.** Methods 1 and 2 operate at different computational levels — CAA targets the shared residual stream (architecture-agnostic); expert de/activation targets the routing mechanism (MoE-specific). If CAA works on dense but poorly on MoE while expert de/activation works well on MoE, this suggests MoE models encode behavioral information in routing decisions rather than in the residual stream — a mechanistic finding, not evidence of "difficulty." We report both methods' effectiveness and side-effect profiles without collapsing them into a single "steerability" score.

**Key comparison:** Does steering work better on the base model, post-SFT model, or post-DPO model? If SFT/DPO disrupts MoE routing, steering on post-trained MoE checkpoints may degrade relative to the base — a finding invisible from SFT metrics alone.

### Experiment 5: Diagnostic Analyses

Instrumented throughout Experiments 1–3:

- **Routing entropy:** Per-layer, logged every 10 steps. Plot entropy trajectories; flag "collapse events" (entropy drops >50% from init). Compare collapse rates between politeness SFT and recommendation SFT — does the nature of the task affect routing stability?
- **Expert utilization Gini coefficient:** Computed over each epoch. Compare pre-training distribution vs. post-SFT (politeness) vs. post-SFT (recommendation) vs. post-DPO.
- **Gradient norms:** Decomposed into router, expert, and attention components.
- **Loss landscape:** For the top-3 SFT checkpoints per architecture per task, compute 2D random-direction loss surface plots (Li et al., 2018).
- **Negative control:** Fine-tune Qwen3-4B with a dummy auxiliary loss (matching MoE load-balancing overhead) to verify any benefit is MoE-specific.
- **Cross-task comparison:** Do the same MoE configs (router schedule, LoRA target, aux loss) work best for both politeness and recommendation, or does MoE require task-specific tuning? This directly tests the practical burden of MoE post-training.

---

## 6. Compute Budget

**Per-run timing estimates** (single A40, QLoRA, ~10K examples):

| Model | SFT Politeness (1 ep) | SFT Rec (1 ep) | DPO (1 ep) | Steering (200 prompts) |
|-------|----------------------|----------------|------------|----------------------|
| Qwen3-4B dense | ~20 min | ~7 min | ~20 min | ~20 min |
| Qwen3-30B-A3B MoE | ~18 min | ~6 min | ~18 min | ~30 min |

**Total runs and wall-clock time (with 2× optimizer ablation):**

| Component | Runs | Avg Min/Run | Total GPU-min | A40-hours |
|-----------|------|-------------|---------------|-----------|
| SFT Politeness — Dense (12 cfg × 3 seeds × ~3 ep avg) | 36 | ~50 | 1,800 | 30h |
| SFT Politeness — MoE (144 cfg × 3 seeds × ~3 ep avg) | 432 | ~40 | 17,280 | 288h |
| SFT Recommendation — Dense | 36 | ~18 | 648 | 11h |
| SFT Recommendation — MoE | 432 | ~15 | 6,480 | 108h |
| DPO — Dense (2 optimizers × 3 β × 3 seeds) | 18 | ~20 | 360 | 6h |
| DPO — MoE (2 optimizers × 3 β × best 3 SFT cfg × 3 seeds) | 54 | ~18 | 972 | 16h |
| Steering (all models, all α, all checkpoints) | ~40 | ~25 | 1,000 | 17h |
| Diagnostics + profiling | — | — | — | 10h |
| Qwen3-8B mandatory runs (both tasks, both optimizers, reduced router sweep) | ~100 | ~25 | 2,500 | 42h |
| OLMoE/OLMo tertiary (optional, fp16, subset of configs) | ~60 | ~10 | 600 | 10h |
| **Total** | | | | **~570 A40-hours** |

**Wall-clock time with 4 GPUs in parallel: ~143 hours (~6 days).**

With phased execution:
- Phase 1a (SFT politeness, Qwen3-4B + MoE, AdamW only): ~40h wall-clock → initial results in <2 days
- Phase 1b (SFT politeness + rec, Muon arm): ~40h wall-clock
- Phase 1c (Qwen3-8B, both tasks, both optimizers): ~11h wall-clock
- Phase 2 (DPO): ~6h wall-clock
- Phase 3 (Steering): ~5h wall-clock
- Phase 4 (OLMoE/OLMo fp16 ablation + Riemannion): ~4h wall-clock

**Fits within a single-node, one-week SLURM allocation.** Phase 1a alone produces the core AdamW-baseline findings. The Qwen3-8B arm is mandatory and brackets the active-param mismatch. The OLMoE arm is optional but provides a quantization-free cross-check.

---

## 7. Statistical Analysis Plan

### 7.1 Pre-Registered Primary Comparisons

To avoid the multiple comparisons problem inherent in selecting "best" configs from a large sweep, we **pre-register** two primary comparisons per task before running experiments:

1. **Primary-1 (default config):** MoE (AdamW, attention-only LoRA, router frozen, aux loss=0.01, LR=5e-5, 3 epochs) vs. Dense-4B (AdamW, attention+MLP LoRA, LR=5e-5, 3 epochs). This represents the "reasonable default" for each architecture.
2. **Primary-2 (best vs. best):** Best MoE config (selected on validation set) vs. best Dense-4B config (selected on validation set). This comparison uses a **held-out test set** not used for config selection, but we acknowledge the selection bias and report it as exploratory.

Significance tests on Primary-1 require no multiple comparison correction. Primary-2 is reported with the caveat that the MoE config was selected from 144 candidates vs. 12 for dense.

### 7.2 General Analysis

- **3 random seeds per configuration.** Report mean ± std.
- **Paired comparisons (pre-registered):** Wilcoxon signed-rank test on Primary-1 and Primary-2.
- **Exploratory sweep analysis:** For all other comparisons across the full config sweep, apply **Benjamini-Hochberg FDR correction** at q=0.05. Report both raw and adjusted p-values.
- **Pareto analysis (no correction needed):** Plot task score (politeness / rec accuracy) vs. alignment tax (MMLU drop). Do MoE and dense define different Pareto frontiers? This is a descriptive analysis, not a hypothesis test.
- **Effect sizes:** Cohen's d. Categorize: small (d<0.2), medium (0.2–0.8), large (d>0.8).
- **Routing collapse detection:** Collapse = Gini > 0.8 or entropy drop > 50%. Report collapse rate per task per optimizer.
- **Cross-task correlation:** Does the best MoE SFT config for politeness also rank well for recommendation? Spearman rank correlation of config rankings across tasks.
- **Optimizer × architecture interaction:** Two-way ANOVA (optimizer × architecture) on primary metrics. The key test: is there a significant interaction term? A significant interaction where Muon specifically helps MoE (but not dense, or helps MoE more) would reframe the "MoE is hard to fine-tune" narrative as an optimizer problem.

---

## 8. Timeline

| Phase | Duration | Activities |
|-------|----------|-----------|
| **Phase 0: Data prep** | Days 1–2 | Prepare Enron + Intel Polite Guard splits; construct DPO pairs via embedding matching; construct Amazon Reviews instruction set; generate CAA contrastive pairs; validate all data with classifiers; install Muon (pip-installable via `modula` or standalone) |
| **Phase 1a: SFT (AdamW)** | Days 3–5 | Run all AdamW SFT configs for both tasks (4 GPUs parallel), collect routing diagnostics. Produces the core baseline findings. |
| **Phase 1b: SFT (Muon)** | Days 6–8 | Repeat SFT sweep with Muon optimizer. Compare routing entropy trajectories, collapse rates, and final scores against AdamW arm. |
| **Phase 1c: SFT (Qwen3-8B)** | Days 9–10 | Mandatory Qwen3-8B runs (both tasks, both optimizers, reduced router sweep). Brackets the active-param mismatch. |
| **Phase 2: DPO** | Day 11 | DPO from best SFT checkpoints (both optimizers) |
| **Phase 3: Steering** | Days 12–13 | CAA + expert steering on base, SFT, DPO checkpoints |
| **Phase 4: Analysis** | Days 14–19 | Statistical tests, optimizer × architecture interaction analysis, visualizations, cross-task comparison |
| **Phase 5: Extension** | Days 20–23 | Optional OLMoE/OLMo fp16 ablation, Riemannion arm, robustness checks, write-up |

**Total: ~3.5 weeks, ~6 days of active GPU time.**

---

## 9. Expected Outputs

1. **Quantitative answer** to whether MoE models are harder to post-train than matched dense models, tested on two qualitatively different tasks (style vs. capability), with effect sizes and significance tests.
2. **Cross-task comparison:** Do MoE post-training difficulties generalize across task types, or are they task-dependent? Does the optimal MoE config transfer across tasks?
3. **Diagnostic characterization** of routing collapse, expert utilization shifts, and gradient dynamics during fine-tuning — compared across politeness and recommendation to identify task-dependent failure modes.
4. **Head-to-head comparison** of CAA steering vs. expert-level steering on MoE for the politeness dimension.
5. **Optimizer × architecture interaction analysis:** First controlled test of whether Muon mitigates MoE-specific post-training difficulties. If Muon closes the gap, this reframes the "MoE is hard to fine-tune" claim as an optimizer mismatch problem rather than an architectural limitation.
6. **Practical recommendations:** Best LoRA target strategy, router freezing schedule, optimizer, and auxiliary loss settings for MoE post-training, with guidance on whether these are task-specific or general.
7. **Open-source release:** Training scripts, evaluation pipeline, diagnostic tools, and all checkpoints/adapters.

---

## 10. Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| Enron-derived DPO pairs may have low topic overlap (noisy pairs) | Embedding-based matching with similarity threshold ≥0.6 filters weak pairs. Intel Polite Guard pairs provide a cleaner backup from the same domain. If total yield <5K, supplement with LLM-generated synthetic pairs (see §4 of `alignment_task_and_data.md`) |
| Recommendation task too different from politeness to enable cross-task conclusions | This is *informative*, not a failure — it means MoE difficulty is task-dependent, which narrows the claim and is itself a contribution |
| Politeness is too simple to stress-test MoE routing | This is the point — narrow single-task fine-tuning is the known failure mode. If MoE handles it fine, that's meaningful |
| Qwen3-4B base may be too weak for coherent recommendation | TALLRec showed LoRA on 7B works with <100 examples; 4B is plausible. Fall back to Qwen3-8B if needed |
| QLoRA quantization may hurt MoE disproportionately | Run a small non-quantized ablation on Qwen3-4B (fits easily at fp16 ~8 GB) |
| Unsloth's default frozen-router behavior may confound results | Use HuggingFace TRL/PEFT directly for primary experiments; our router ablation explicitly tests frozen vs. unfrozen |
| Amazon Reviews data contamination in Qwen3 pretraining | Use the "Lost in Sequence" shuffling test (arXiv:2502.13909) to check if models already "know" the answers; if so, use a less common dataset (e.g., Steam game reviews) |
| Muon optimizer mismatch with AdamW-pretrained Qwen3 | This is a known confound (MuonAll, 2025). We control for it by testing Muon on *both* architectures — if Muon hurts dense models too, the mismatch is architecture-general and we can partial it out. If Muon specifically helps MoE, the architecture interaction is the finding. |
| Muon implementation complexity (Newton-Schulz iterations, hybrid optimizer) | Use the established `modula` / `muon-optimizer` PyPI packages. Muon is a drop-in replacement for AdamW on 2D params; the hybrid wrapper handles 1D fallback automatically. |

---

## 11. Relation to Prior Work in This Project

This proposal is a **pragmatic pivot** from the from-scratch training approach in `combined_proposal.md`. That proposal trains matched dense, MoE, and Sparse-Reg models from scratch on Marin at 150M–300M scale. This proposal instead:

- Uses **pre-trained Qwen3 models** (eliminating the ~17 training runs and focusing compute entirely on post-training experiments)
- Drops the **Sparse-Reg** condition (no off-the-shelf Sparse-Reg models exist in the Qwen family)
- Adds **personalized recommendation** as a second evaluation axis (leveraging our RecSys survey)
- Retains the **same politeness task, datasets, and evaluation pipeline** from the from-scratch proposal

The two approaches are complementary: this proposal answers "are existing MoE models harder to post-train?" while the Marin proposal answers "does the choice of sparsity method during pre-training affect downstream controllability?" Results from this proposal directly inform whether the Marin proposal's more ambitious scope is warranted.

---

## 12. Key References

### Politeness
- Danescu-Niculescu-Mizil, C. et al. "A Computational Approach to Politeness." ACL 2013. [arXiv:1306.6078](https://arxiv.org/abs/1306.6078)
- Madaan, A. et al. "Politeness Transfer: A Tag and Generate Approach." ACL 2020. [arXiv:2004.14257](https://arxiv.org/abs/2004.14257)
- Xu, W. et al. "Pay Attention to Your Tone" (PoliteRewrite). 2022. [arXiv:2212.10190](https://arxiv.org/abs/2212.10190) — **Note: dataset not publicly released as of Feb 2026**
- Intel Polite Guard (dataset + model). [HuggingFace dataset](https://huggingface.co/datasets/Intel/polite-guard) · [HuggingFace model](https://huggingface.co/Intel/polite-guard) · [GitHub](https://github.com/intel/polite-guard)
- ConvoKit Politeness Strategies. [convokit.cornell.edu](https://convokit.cornell.edu/documentation/politenessStrategies.html)

### MoE Post-Training
- Shen, S. et al. "Mixture-of-Experts Meets Instruction Tuning." ICLR 2024. [arXiv:2305.14705](https://arxiv.org/abs/2305.14705)
- Fayyaz, M. et al. "Steering MoE LLMs via Expert (De)Activation." 2025. [arXiv:2509.09660](https://arxiv.org/abs/2509.09660)
- Qwen Team. "Qwen3 Technical Report." 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

### Tertiary Models
- Muennighoff, N. et al. "OLMoE: Open Mixture-of-Experts Language Models." 2024. [arXiv:2409.02060](https://arxiv.org/abs/2409.02060)
- Groeneveld, D. et al. "OLMo: Accelerating the Science of Language Models." ACL 2024. [arXiv:2402.00838](https://arxiv.org/abs/2402.00838)

### Personalized Recommendation
- Bao, K. et al. "TALLRec: An Effective and Efficient Tuning Framework." RecSys 2023. [arXiv:2305.00447](https://arxiv.org/abs/2305.00447)
- Wu, L. et al. "A Survey on LLMs for Recommendation." WWW 2024. [arXiv:2305.19860](https://arxiv.org/abs/2305.19860)
- Liu, Q. et al. "LLM Enhanced Recommender Systems: A Survey." SIGKDD 2025. [arXiv:2412.13432](https://arxiv.org/abs/2412.13432)
- "Lost in Sequence" (sequence shuffling test). 2025. [arXiv:2502.13909](https://arxiv.org/abs/2502.13909)
- "Do LLMs Memorize Recommendation Datasets?" SIGIR 2025. [ACM DL](https://dl.acm.org/doi/10.1145/3726302.3730178)

### Optimizers
- Liu, Z. et al. "Muon is Scalable for LLM Training" (Moonlight). 2025. [arXiv:2502.16982](https://arxiv.org/abs/2502.16982) — trained 3B/16B MoE with Muon; found higher SVD entropy in router weights vs. AdamW
- Jordan, K. "Muon: An optimizer for hidden layers in neural networks." 2024. [Blog](https://kellerjordan.github.io/posts/muon/)
- Haikal, T. et al. "LoRA meets Riemannion: Muon Optimizer for Parametrization-independent Low-Rank Adapters." 2025. [arXiv:2507.12142](https://arxiv.org/abs/2507.12142)
- Deshpande, A. et al. "MuonAll: Muon Variant for Efficient Finetuning of LLMs." 2025. [arXiv:2511.06086](https://arxiv.org/abs/2511.06086) — found Muon SFT performs on par with AdamW SFT
- "On Quantizing the State of the Muon Optimizer" (8-bit Muon). 2025. [arXiv:2509.23106](https://arxiv.org/abs/2509.23106)

### Steering & Alignment
- Rimsky, N. et al. "Steering Llama 2 via Contrastive Activation Addition." ACL 2024. [arXiv:2312.06681](https://arxiv.org/abs/2312.06681)
- Rafailov, R. et al. "Direct Preference Optimization." NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- "Endogenous Resistance to Activation Steering." 2026. [arXiv:2602.06941](https://arxiv.org/abs/2602.06941)
- Li, H. et al. "Visualizing the Loss Landscape of Neural Nets." NeurIPS 2018.