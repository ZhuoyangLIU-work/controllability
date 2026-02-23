# Proposal Feedback: MoE vs. Dense Post-Training

## Overall Assessment

This is a **well-structured and largely valid** research proposal. The research question (is MoE harder to post-train than dense?) is timely, underexplored in controlled settings, and practically relevant. The experimental design is thorough, the data choices are honest about availability, and the compute budget is realistic. That said, there are several validity concerns ranging from moderate to significant.

---

## Strengths

1. **Clear operationalization (§1.1):** The six axes defining "harder" (lower ceiling, higher variance, instability, faster overfitting, larger alignment tax, steering fragility) are concrete and measurable. This prevents the study from being unfalsifiable.

2. **Two complementary tasks:** Politeness (style) vs. recommendation (capability) is a smart design. The argument that MoE difficulties should manifest differently across these axes is well-reasoned.

3. **Controlled comparison design:** Using Qwen3-4B vs. Qwen3-30B-A3B with matched active parameters and the same model family/tokenizer/training pipeline is the right approach. Using **base** checkpoints avoids conflating pre-existing RLHF quality.

4. **Data availability honesty:** Explicitly noting PoliteRewrite is unavailable and designing around it is good practice. The contingency for GYAFC is reasonable.

5. **Thorough ablation space:** Router freezing schedules (R1/R2/R3), LoRA target selection (attention-only vs. attention+experts), and auxiliary loss sweeps are well-chosen MoE-specific dimensions.

6. **Risk table (§10):** Thoughtful, honest, and paired with concrete mitigations.

---

## Validity Concerns (ordered by severity)

### 1. Active Parameter Mismatch (~33% gap)

The proposal calls Qwen3-4B (4B active) and Qwen3-30B-A3B (3B active) "nearly identical (~3-4B)," but this is a **33% difference in active computation per forward pass**. This confounds interpretation in both directions:
- If MoE outperforms dense: is it architecture or fewer active parameters?
- If dense outperforms MoE: the 33% extra compute advantage weakens the finding.

**Recommendation:** The Qwen3-8B "optional capacity check" should be **mandatory**, not optional. At minimum, this mismatch must be prominently stated as a limitation, not downplayed.

### 2. QLoRA May Interact Asymmetrically with Dense vs. MoE

Quantizing 30B total parameters to 4-bit NF4 may distort expert representations and routing behavior in ways that don't affect the 4B dense model. The proposed mitigation (fp16 ablation on Qwen3-4B only) is one-sided — it validates quantization effects on the dense side but not on MoE. A non-quantized MoE run would be ideal but likely doesn't fit in 48GB, making this a **genuine, hard-to-mitigate limitation** that deserves more prominence.

### 3. Multiple Comparisons Problem

72 MoE configs x 3 seeds = 216 SFT runs per task. Selecting the "best" config from 72 candidates and comparing it to the best of 6 dense configs introduces severe selection bias. The statistical plan (§7) mentions Wilcoxon signed-rank tests but **does not discuss multiple comparison correction** (Bonferroni, Benjamini-Hochberg FDR, etc.). The matching strategy between 72 MoE configs and 6 dense configs for paired tests is also unclear.

**Recommendation:** Pre-register a primary comparison (e.g., best MoE with frozen router vs. best dense, both at best LR/epoch), and treat the rest as exploratory. Or use the full config sweep for Pareto analysis only, not for significance tests.

### 4. Recommendation Task May Be Too Simple

The TALLRec binary Yes/No task is extremely narrow. If both architectures reach ~80%+ accuracy with 10K examples, the comparison tells us little about MoE difficulty. The proposal frames "no difference" as informative, which is **valid in principle** but risks producing a null result with no mechanistic insight.

**Recommendation:** Consider a harder variant — e.g., ranking multiple candidates rather than binary classification, or using a more diverse dataset like a multi-domain recommendation setting.

### 5. CAA on MoE Is Theoretically Underspecified

In a dense model, the residual stream integrates all FFN computation; in MoE, it integrates only the top-K experts' outputs. Steering the residual stream may therefore have qualitatively different effects for reasons unrelated to "difficulty" — it's intervening on a fundamentally different computational structure. The Expert (De)Activation method (Method 2) is a better MoE-specific approach, but the comparison between CAA and Expert (De)Activation isn't apples-to-apples. This conflation risks misattributing architectural differences as "difficulty."

### 6. Base Models at 4B Scale for Instruction-Following

TALLRec was validated on instruction-tuned models (Alpaca/LLaMA-7B-chat), not raw base models. Using Qwen3-4B-**Base** for the recommendation task means the 10K SFT examples must simultaneously teach instruction-following format AND recommendation content. This may be insufficient at 4B scale, producing artifacts that look like "MoE difficulty" but are actually "base model too weak" artifacts. The proposal notes this risk for Qwen3-4B but the mitigation (fall back to 8B) would break the active-parameter matching.

---

## Minor Issues

- **Timing estimates may be optimistic.** 33GB of 48GB leaves only 15GB headroom for the MoE model; peak activation memory during backprop may force smaller batch sizes, extending wall-clock.
- **Alignment tax baselines.** MMLU/ARC/HellaSwag on Qwen3-4B-**Base** at 4-bit quantization may produce near-random scores, making "tax" hard to measure.
- **The "same family" claim** is limited — these are independently trained models that share a family name and tokenizer but not weights. Pre-training data distribution differences could contribute to any observed gap.
- **§4.1 Phase 0 timeline** still references "PoliteRewrite/Enron splits" despite §4.1 body correctly noting PoliteRewrite is unavailable.

---

## Model Selection: Recommended Alternative

### Primary Pair: OLMoE-1B-7B + OLMo-1B (Allen AI)

This pairing addresses most of the confounds identified above.

| Property | OLMoE-1B-7B (MoE) | OLMo-1B (Dense) |
|----------|-------------------|-----------------|
| **Active params** | ~1.3B | 1B |
| **Total params** | 6.9B | 1B |
| **Training data** | OLMoE-Mix (DCLM + Dolma components) | Dolma |
| **Base checkpoint** | Yes | Yes |
| **License** | Apache 2.0 | Apache 2.0 |
| **Truly open** | Weights, code, data, training logs, intermediate checkpoints | Same |

#### Why this is better than the Qwen3 pairing

1. **Eliminates the QLoRA confound entirely.** At 6.9B total (MoE) and 1B (dense), both models fit comfortably on a single A40 in **bf16/fp16 without quantization**. Full LoRA or even full fine-tuning is feasible. This was the #2 validity concern.

2. **Active param match is comparable:** 1.3B vs 1B (~30%) is similar to Qwen3's 3B vs 4B (~33%), but without the quantization confound.

3. **Fully open.** Training data, code, logs, and intermediate checkpoints are all released. Qwen3's training data is closed.

4. **The OLMoE paper itself ran controlled dense-vs-MoE ablations** on matched data, providing a built-in baseline to compare against.

5. **Faster iteration.** At 1B active params, each SFT run will take minutes, not 15-20 minutes. The 216-run MoE sweep becomes trivially fast.

#### Caveats

- **Training data is partially different** between the released OLMoE and OLMo-1B checkpoints (OLMoE-Mix vs. Dolma). The OLMoE paper's internal ablations used matched data, but the public checkpoints don't exactly match.
- **1B may be too weak** for the recommendation task. Needs validation.
- **Smaller community** than Qwen — fewer third-party tools/benchmarks specific to OLMo.

### Other Pairs Considered but Inferior

| Pair | Issue |
|------|-------|
| Qwen2.5-MoE-A2.7B + Qwen2.5-3B | Upcycled from 1.8B (not from-scratch), confounds the comparison |
| DeepSeekMoE-16B | No matched dense model at ~2.8B active; restrictive license |
| JetMoE-8B | No matched dense model |
| Phi-3.5-MoE + mini | No base checkpoints (instruct-only); 6.6B vs 3.8B active mismatch |
| Mixtral + Mistral-7B | 13B vs 7B active — 2x mismatch; too large |

### Recommended Strategy

**Use OLMoE + OLMo as the primary pair**, and keep Qwen3 as a secondary/replication pair. This gives you:

- A clean, unquantized comparison at 1B scale (OLMoE)
- A larger-scale replication with QLoRA at 3-4B scale (Qwen3)
- Two model families, strengthening generalizability claims

The 1B-scale experiments will be fast enough (~3-5 min/run) that the 216-run MoE sweep becomes a ~12-hour job on 4 GPUs, with no quantization artifacts to worry about.

---

# Proposal v2 Feedback

## What Was Addressed

### 1. Active Parameter Mismatch — Well Addressed

Qwen3-8B is now **mandatory** (§3), the 33% gap is explicitly acknowledged, and the bracketing logic is clearly stated: if MoE falls between Dense-4B and Dense-8B, active params explain it; if MoE underperforms both, architectural difficulty is implicated.

### 2. Multiple Comparisons — Well Addressed

§7.1 adds pre-registered primary comparisons:
- **Primary-1** (default config): no correction needed.
- **Primary-2** (best-vs-best): uses held-out test set, reported as exploratory with acknowledged selection bias.
- **Exploratory sweep**: Benjamini-Hochberg FDR at q=0.05.

This is solid statistical practice.

### 3. CAA on MoE Theoretically Underspecified — Well Addressed

The "Structural caveat" (Experiment 4) and "Interpretation framework" clearly separate residual-stream steering from routing-level interventions and avoid collapsing them into a single "steerability" score. The framing — that different CAA effectiveness on MoE may reflect *where* behavioral information is encoded (routing vs. residual stream), not "difficulty" — is the right interpretation.

---

## What Was Not Addressed

### 4. Recommendation Task Simplicity — Still Present

The binary Yes/No TALLRec format remains unchanged. If both architectures saturate at ~80%+ accuracy, the comparison yields no insight. A harder variant (candidate ranking, multi-domain, or open-ended generation) would stress-test the architectures more meaningfully.

### 5. Base Models at 4B for Instruction-Following — Still Present

Same risk (10K SFT examples must teach both instruction format and recommendation content simultaneously on a base model), same mitigation (fall back to 8B, which breaks the active-param matching).

---

## New Issues in v2

### 1. Scope Creep from the Optimizer Dimension (High Severity)

The Muon ablation doubles the experimental matrix:
- MoE configs: 72 → 144
- MoE SFT runs per task: 216 → 432
- Total compute: ~277 → ~570 A40-hours
- Wall-clock: ~70h → ~143h (6 days with zero downtime/failures)

A one-week SLURM allocation with 6 days of continuous GPU utilization leaves essentially no margin for failed runs, debugging, or re-runs. This is very tight.

### 2. Muon for Fine-Tuning Is Underexamined (High Severity)

The core hypothesis for RQ5 — that Muon's higher SVD entropy in router weights will mitigate routing collapse during fine-tuning — rests on the Moonlight paper's **pretraining** findings. But:

- The proposal itself cites MuonAll (2511.06086), which found Muon SFT performs **on par** with AdamW SFT — no differentiation.
- Moonlight's SVD entropy observation was about weights learned *during pretraining from scratch*, not about what happens when fine-tuning an AdamW-pretrained model with Muon.
- The speculative leap from "Muon produces higher SVD entropy during pretraining" to "Muon fine-tuning of an AdamW-pretrained model will mitigate routing collapse" is not well-justified.

If Muon doesn't differentiate during fine-tuning (as MuonAll suggests), RQ5 is likely a null result that consumed ~50% of the compute budget. The risk-reward ratio is unfavorable compared to, e.g., promoting OLMoE from optional to mandatory (which eliminates a known confound rather than testing a speculative hypothesis).

### 3. DPO Section Inconsistency (Low Severity)

Experiment 3 (§5) lists "Dense: 9 runs, MoE: 27 runs" but the compute table (§6) lists "Dense: 18, MoE: 54" (accounting for 2 optimizers). The experiment description doesn't mention the optimizer dimension for DPO. These numbers need to be reconciled.

### 4. "Reduced Router Sweep" for Qwen3-8B Is Confusing (Low Severity)

The compute table describes Qwen3-8B mandatory runs with "reduced router sweep," but Qwen3-8B is a dense model — it has no router. This appears to be a copy-paste artifact. Clarify what the ~100 runs for 8B actually consist of (presumably: 2 optimizers × 2 LR × 3 epochs × 3 seeds × 2 tasks = 72 runs, plus DPO and steering).

### 5. 8-bit Muon with QLoRA Is Unvalidated (Medium Severity)

Line 74 references "paged AdamW/Muon 8-bit" but Muon's Newton-Schulz orthogonalization step does not straightforwardly compose with bitsandbytes paged 8-bit optimizers. The cited 8-bit Muon paper (2509.23106) may not be integrated into standard tooling (bitsandbytes, PEFT, TRL). A proof-of-concept confirming this works should precede committing 50% of the compute budget to Muon runs.

### 6. OLMoE Still Optional Despite Budget Expansion (Medium Severity)

The QLoRA confound was the #2 severity concern in v1. v2 expanded the compute budget by ~300 A40-hours for the optimizer ablation but kept OLMoE/OLMo as an optional Phase 5 extension (~10 A40-hours). This is a questionable trade-off:

- OLMoE eliminates a **known** confound (quantization asymmetry) for ~10 A40-hours.
- Muon tests a **speculative** hypothesis (optimizer mitigates routing collapse) for ~290 additional A40-hours.

Consider swapping priorities: make OLMoE mandatory and Muon optional, or at minimum run a small Muon pilot (one config, one task) before committing to the full sweep.

---

## Summary: v1 → v2 Progress

| Concern | v1 Severity | v2 Status |
|---------|-------------|-----------|
| Active param mismatch | High | **Resolved** (8B mandatory, bracketing logic) |
| QLoRA confound | High | Partially addressed (OLMoE added but still optional) |
| Multiple comparisons | High | **Resolved** (pre-registered comparisons, FDR) |
| Recommendation task simplicity | Medium | Not addressed |
| CAA theory gap | Medium | **Resolved** (structural caveat, interpretation framework) |
| Base model weakness at 4B | Medium | Not addressed |
| PoliteRewrite reference in timeline | Low | **Resolved** (Phase 0 now correct) |

| New in v2 | Severity |
|-----------|----------|
| Scope creep (optimizer doubles matrix) | High |
| Muon fine-tuning hypothesis is speculative | High |
| DPO section inconsistency | Low |
| "Reduced router sweep" for dense 8B | Low |
| 8-bit Muon + QLoRA unvalidated | Medium |
| OLMoE still optional despite budget growth | Medium |

### Overall v2 Verdict

v2 successfully resolves the three most critical concerns from v1 (active param mismatch, multiple comparisons, CAA theory). However, it introduces a new high-severity concern: the Muon optimizer ablation doubles the experimental matrix based on a speculative hypothesis that existing evidence (MuonAll) suggests may yield a null result. The recommendation is to **pilot the Muon arm** (single config, single task, both architectures) before committing to the full sweep, and to **promote OLMoE from optional to mandatory** given that it addresses a known confound at minimal compute cost.

---

# Proposal v3 Feedback

## What Was Addressed from v2 Feedback

All six v2 concerns are resolved:

### 1. Scope Creep from Optimizer Dimension — Resolved

Muon is relegated to optional Phase 7. Core experiments use AdamW only. Config counts return to v1 levels (72 MoE, 6 dense per task). Core compute budget drops from ~570 to **~294 A40-hours**, with ~74 hours wall-clock — comfortably within a one-week SLURM allocation with ~50% headroom for reruns and debugging.

### 2. Muon Fine-Tuning Hypothesis — Resolved

Muon is now explicitly labeled as speculative, with honest acknowledgment that MuonAll found no fine-tuning differentiation. The 8-bit Muon tooling concern is addressed with a proof-of-concept gate before committing compute, and a fallback plan (full-precision Muon on OLMo-1B).

### 3. DPO Section Inconsistency — Resolved

DPO section now consistently reports "Dense: 9 runs, MoE: 27 runs" and explicitly states all DPO uses AdamW (line 221).

### 4. "Reduced Router Sweep" for Qwen3-8B — Resolved

Compute table now correctly says "Qwen3-8B mandatory dense runs (both tasks, dense config sweep)" — no more confusing router language for a dense model.

### 5. 8-bit Muon + QLoRA Unvalidated — Resolved

Addressed with a gating strategy (§10): proof-of-concept on 1 config before committing, with fp16 Muon on OLMo-1B as fallback.

### 6. OLMoE Now Mandatory — Resolved

OLMoE/OLMo is promoted from optional Phase 5 to **mandatory Phase 3** (§3, §8). RQ5 is now a proper research question about the quantization confound. Primary-3 is a pre-registered comparison. This is the single most important structural change in v3.

---

## Previously Unaddressed Items: Progress

### Recommendation Task Simplicity — Partially Addressed

v3 adds a **ranking evaluation** (§4.2): for each test user, present 10 candidates (1 positive + 9 negatives), score with Yes probability, report Hit@1, Hit@5, NDCG@10. This is smart — it tests whether the model learned genuine preference signals without requiring additional training data or changing the training format. The training task remains binary Yes/No, but the evaluation is now meaningfully harder.

### Base Models at 4B for Instruction-Following — Not Addressed

Same risk, same mitigation. Note that this concern now extends to OLMo-1B at **1B** active params, which is even more likely to struggle with the recommendation instruction format.

---

## Remaining and New Issues in v3

### 1. OLMo-1B May Be Too Weak for Recommendation (Medium Severity)

If Qwen3-4B at 4B active params is flagged as potentially too weak for TALLRec-style recommendation, OLMo-1B at 1B is substantially riskier. A 1B base model may fail to follow the instruction format at all with only 10K SFT examples, producing floor-level performance on both MoE and dense sides — rendering the recommendation comparison uninformative for the OLMoE pair. The politeness task (a simpler stylistic shift) is more likely to work at 1B scale.

**Suggestion:** Consider running the OLMoE/OLMo pair on politeness only, or add a quick validation check in Phase 0 (generate a few recommendation outputs from both base models to assess baseline instruction-following capability).

### 2. Cross-Family Comparison Validity (Low-Medium Severity)

The two-way ANOVA (architecture × quantization) in §7.2 treats model family and quantization as separable factors, but they are confounded: Qwen3 uses QLoRA while OLMoE uses fp16, AND they are different model families (different sizes, training data, attention configs). A significant architecture × quantization interaction could be attributed to model family differences rather than quantization per se.

The proposal acknowledges this ("less controlled than Qwen3") but the statistical plan doesn't explicitly state this limitation. The ANOVA is better framed as "does the MoE-dense gap replicate across model families and precision regimes?" rather than cleanly isolating quantization.

### 3. Title Says "v2" (Trivial)

Line 1 still reads "Research Proposal v2" — should be "v3."

### 4. OLMoE Config Sweep Is Reduced but Unspecified (Low Severity)

The compute table lists ~80 OLMoE runs and ~30 OLMo runs, which is smaller than the full Qwen3 sweep (216 MoE + 18 dense). This is reasonable for compute reasons, but the proposal doesn't specify which subset of configs is run. Recommendation: use the pre-registered default config + a reduced sweep (e.g., fix router schedule to R1, sweep only LR and epochs) to keep OLMoE results comparable to Primary-1.

---

## Summary: v1 → v2 → v3 Progress

| Original Concern (v1) | v1 Severity | v2 Status | v3 Status |
|------------------------|-------------|-----------|-----------|
| Active param mismatch | High | **Resolved** | **Resolved** |
| QLoRA confound | High | Partial | **Resolved** (OLMoE mandatory) |
| Multiple comparisons | High | **Resolved** | **Resolved** |
| Recommendation task simplicity | Medium | Not addressed | Partially addressed (ranking eval) |
| CAA theory gap | Medium | **Resolved** | **Resolved** |
| Base model weakness at 4B | Medium | Not addressed | Not addressed (now also applies to OLMo-1B) |

| v2 Concern | v2 Severity | v3 Status |
|------------|-------------|-----------|
| Scope creep (optimizer) | High | **Resolved** (Muon optional Phase 7) |
| Muon hypothesis speculative | High | **Resolved** (acknowledged, gated) |
| DPO section inconsistency | Low | **Resolved** |
| Router sweep for dense 8B | Low | **Resolved** |
| 8-bit Muon unvalidated | Medium | **Resolved** (PoC gate + fallback) |
| OLMoE still optional | Medium | **Resolved** (mandatory Phase 3) |

| New in v3 | Severity |
|-----------|----------|
| OLMo-1B too weak for recommendation | Medium |
| Cross-family ANOVA confound | Low-Medium |
| Title says "v2" | Trivial |
| OLMoE config subset unspecified | Low |

### Overall v3 Verdict

v3 is a **well-balanced, execution-ready proposal**. All high-severity concerns from v1 and v2 are resolved. The core compute budget (~294 A40-hours, ~3 days wall-clock) is realistic with genuine headroom. The two-model-family design (Qwen3 with QLoRA + OLMoE/OLMo unquantized) is the right structure for isolating architectural effects from quantization artifacts. The remaining issues are minor and can be handled during execution (validate OLMo-1B on recommendation before committing, specify the OLMoE config subset, fix the title).
