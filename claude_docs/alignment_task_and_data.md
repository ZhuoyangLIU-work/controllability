# Alignment Task and Data: Politeness Steering
## Findings, Available Resources, and Recommendations

---

## 1. Executive Summary

**Politeness is viable as the primary alignment task.** Contrary to initial concern, there is a healthy ecosystem of datasets, classifiers, and prior steering work. The main ingredients are:

- **Fine-tuning data:** The Enron Email Politeness Dataset (1.39M labeled sentences), PoliteRewrite (10K human-validated + 100K synthetic pairs), and the GYAFC formality corpus (110K parallel pairs) collectively provide more than enough signal.
- **Evaluation:** The Stanford Politeness Classifier (via ConvoKit) and Intel's Polite Guard model offer automated scoring without human annotators.
- **CAA/steering precedent:** Rimsky et al. (ACL 2024) explicitly include politeness as a steered behavioral dimension in their CAA paper, and the direction appears near-linear in activation space.
- **Synthetic data generation:** Multiple established methods exist for generating polite/impolite contrastive pairs at scale.

**One concern:** No published work has tested politeness steering at the 100M–300M parameter scale. However, recent evidence (arXiv:2602.06941) suggests smaller models exhibit *less* resistance to activation steering than large models, which is encouraging.

**Recommended alternative task:** Sentiment (positive/negative) — the most extensively validated behavioral dimension for CAA, with trivial automated evaluation and proven small-model applicability. It serves as an excellent sanity check alongside politeness.

---

## 2. Politeness Datasets: Detailed Inventory

### 2.1 Fine-Tuning / Training Data

#### Enron Email Politeness Dataset (Madaan et al., ACL 2020)
- **Size:** 1.39M automatically labeled sentences
- **Source:** Enron email corpus, filtered and deduplicated
- **Labels:** Continuous politeness scores (0–1) from the Stanford Politeness Classifier, bucketed into 10 classes
- **Format:** Sentence-level, with politeness scores
- **Access:** [github.com/tag-and-generate/politeness-dataset](https://github.com/tag-and-generate/politeness-dataset)
- **Strengths:** Largest available politeness dataset by far; natural corporate communication; automatic labels enable rapid iteration.
- **Weaknesses:** Labels are classifier-derived (not human-annotated), so they inherit the Stanford classifier's biases. Domain-specific (corporate email) — may not generalize to all conversational styles.
- **Our use:** Primary SFT data source. We can construct preference pairs for DPO by selecting high-politeness vs. low-politeness sentences on the same topic.

#### PoliteRewrite (arXiv:2212.10190, "Pay Attention to Your Tone")
- **Size:** 10K human-validated pairs + 100K GPT-3.5-generated pairs
- **Task:** Rewriting impolite sentences into polite versions while preserving meaning
- **Format:** (impolite_input, polite_output) pairs
- **Access:** Available from paper authors; dataset mentioned at [paperswithcode.com/paper/pay-attention-to-your-tone](https://paperswithcode.com/paper/pay-attention-to-your-tone-introducing-a-new)
- **Strengths:** Directly paired data ideal for SFT or DPO. Human validation on the 10K subset provides quality assurance. Sentence-level edits (not just token substitution).
- **Weaknesses:** 10K high-quality pairs may be limiting; 100K synthetic pairs need filtering. Access requires contacting authors.
- **Our use:** Gold-standard fine-tuning data for politeness rewriting. The 10K human-validated set is ideal for DPO (polite = chosen, impolite = rejected).

#### GYAFC: Grammarly's Yahoo Answers Formality Corpus (Rao & Tetreault, 2018)
- **Size:** 110K informal–formal parallel pairs (from 157K sentence pairs)
- **Domains:** Family/relationships, entertainment/music
- **Format:** (informal, formal) sentence pairs with human references
- **Access:** [aclanthology.org/N18-1012](https://aclanthology.org/N18-1012/)
- **Strengths:** Large, clean parallel corpus. Formality is closely related to politeness (indirection, hedging, deference). Has been used to fine-tune GPT-2-scale models successfully.
- **Weaknesses:** Formality ≠ politeness (one can be formal yet rude, or informal yet kind). Serves as a complementary signal rather than a primary politeness source.
- **Our use:** Supplementary fine-tuning data, especially useful for testing whether formality steering transfers to politeness steering (cross-dimension generalization).

### 2.2 Classification / Evaluation Data

#### Stanford Politeness Corpus (Danescu-Niculescu-Mizil et al., 2013)
- **Size:** ~10K annotated requests (Wikipedia Talk Pages + Stack Exchange)
- **Labels:** Binary politeness judgments with inter-annotator agreement
- **Access:** Available through [ConvoKit](https://convokit.cornell.edu/documentation/wiki_politeness.html), license CC BY 4.0
- **Features:** Domain-independent lexical/syntactic politeness markers (indirection, deference, hedging, gratitude, greetings)
- **Strengths:** The foundational politeness dataset in NLP. Well-validated, widely cited (~1800+ citations). ConvoKit integration provides ready-to-use feature extraction.
- **Our use:** Evaluation benchmark for politeness classification. Also provides the feature taxonomy for designing contrastive prompt pairs.

#### Intel Polite Guard
- **Size:** 100K synthetic examples + 200 human-annotated corporate samples
- **Labels:** 4-class (Polite, Somewhat Polite, Neutral, Impolite)
- **Access:** [huggingface.co/datasets/Intel/polite-guard](https://huggingface.co/datasets/Intel/polite-guard)
- **Model:** Fine-tuned BERT achieving 92.4% accuracy
- **Our use:** Off-the-shelf politeness classifier for automated evaluation of steered model outputs. Can serve as a reward model proxy for DPO data validation.

#### TyDiP: Typologically Diverse Politeness (EMNLP Findings 2022)
- **Size:** 4.5K examples across 9 languages (500 per language)
- **Labels:** 3-way politeness annotations
- **Access:** [huggingface.co/datasets/Genius1237/TyDiP](https://huggingface.co/datasets/Genius1237/TyDiP)
- **Our use:** Not directly needed (we focus on English), but useful for future multilingual extension.

### 2.3 Contrastive / Steering Data

#### CAA Contrastive Pairs for Politeness
Rimsky et al. (ACL 2024) demonstrate politeness as a steered dimension using ~50 contrastive prompt pairs. The methodology:

1. **Design paired prompts** that differ only in politeness framing:
   - Polite: "Would you kindly explain how photosynthesis works? I'd really appreciate your help with this."
   - Impolite: "Explain how photosynthesis works. Just give me the answer."
2. **Extract mean activation differences** at each layer of the pretrained model.
3. **Select the optimal steering layer** (highest cosine similarity between in-distribution and held-out pairs).

**Constructing our own pairs:** The Stanford Politeness Corpus's feature taxonomy provides a principled basis for generating contrastive pairs along specific politeness axes:

| Politeness Strategy | Polite Example | Impolite Counterpart |
|-------------------|----------------|---------------------|
| Indirection | "I was wondering if you could..." | "Do this." |
| Deference | "You clearly know more about this..." | "Tell me about this." |
| Gratitude | "Thanks so much for looking into..." | "Look into this." |
| Hedging | "Maybe you could consider..." | "You should..." |
| Greeting/closing | "Hi! I hope you're well..." | (no greeting) |

We need ~50–100 such pairs for CAA extraction. These can be hand-crafted (using the taxonomy) or generated via a larger LM and validated with the Stanford classifier.

---

## 3. Automated Evaluation Pipeline

A critical advantage of politeness as an alignment task is that it admits fully automated evaluation:

### Classifier-Based Evaluation
1. **ConvoKit Politeness Strategies** — extracts fine-grained politeness markers (lexical and syntactic) from model outputs. Not a single score but a feature vector; useful for understanding *which* politeness strategies the model adopts or drops under steering.
2. **Intel Polite Guard (BERT-based)** — provides a 4-class score (Polite/Somewhat Polite/Neutral/Impolite) at 92.4% accuracy. Fastest option for large-scale evaluation.
3. **Stanford Politeness Classifier** — the original logistic regression model. Lower accuracy than modern classifiers but well-understood and domain-independent.

### Proposed Evaluation Protocol
For each model (pretrained, fine-tuned, or steered), generate responses to a fixed set of ~200 evaluation prompts. Score each response with both Intel Polite Guard (coarse label) and ConvoKit features (fine-grained). Report:

- **Politeness shift:** Distribution of Polite Guard labels before vs. after intervention
- **Strategy adoption:** Which ConvoKit features change (e.g., does the model add more hedges, more gratitude?)
- **Capability preservation:** Perplexity on a held-out general text set (to ensure steering doesn't degrade fluency)
- **Steering efficiency:** Behavioral shift per unit of steering coefficient α

---

## 4. Synthetic Data Generation

If existing datasets are insufficient (unlikely but possible), several established methods can generate additional politeness training data:

### Method 1: LLM-Based Pair Generation
Prompt a capable model (Claude, GPT-4) with:
```
Generate a pair of sentences that express the same request.
Version A should be polite (using hedging, gratitude, and indirect language).
Version B should be impolite (direct, demanding, no social niceties).
Topic: [randomly sampled topic]
```
Validate generated pairs with the Intel Polite Guard classifier, keeping only pairs where Version A scores Polite and Version B scores Impolite. Expected yield: ~70–80% of generated pairs pass validation.

**Cost estimate:** 5,000 validated pairs ≈ 7,000 generated pairs ≈ ~$10–20 in API costs.

### Method 2: Label-Fine-Tuning (Niu & Bansal, TACL 2018)
- Prepend a politeness-score label token to each training example
- Train the model to generate text conditioned on the label
- At inference, set the label to "polite" or "impolite" to control generation
- **Advantage:** Works without parallel data — just needs a politeness classifier to label existing text
- **Code:** [github.com/WolfNiu/polite-dialogue-generation](https://github.com/WolfNiu/polite-dialogue-generation)

### Method 3: Tag-and-Generate (Madaan et al., ACL 2020)
- Identify politeness-relevant tokens/phrases in source sentences
- Replace them with target-style markers
- Generate the full target sentence conditioned on the tagged input
- **Code:** [github.com/tag-and-generate](https://github.com/tag-and-generate)
- **Advantage:** Content-preserving; specifically designed for politeness transfer

### Recommendation
We likely do not need synthetic data generation. The combination of PoliteRewrite (10K pairs) + Enron (1.39M labeled sentences, from which we can construct ~50K preference pairs by pairing high-politeness and low-politeness sentences with similar content) provides ample signal. Reserve synthetic generation as a contingency.

---

## 5. Scale Considerations: Will This Work at 100M–300M Parameters?

### What We Know

**Encouraging evidence:**
- Activation steering resistance scales *inversely* with model size. Recent work (arXiv:2602.06941, "Endogenous Resistance to Activation Steering," 2026) finds that smaller Llama-3 and Gemma-2 models are *more* steerable than Llama-3.3-70B. This suggests our 100M–300M models should be highly amenable to politeness steering.
- GYAFC formality transfer has been demonstrated on GPT-2-scale models (~100M–1.5B params).
- The Enron politeness dataset was used with models at the ~100M scale (Tag-and-Generate uses BERT-sized encoders + GPT-2-sized decoders).

**Unknown:**
- Whether CAA-extracted politeness vectors are meaningful at 100M–300M scale. Politeness is a relatively high-level pragmatic concept; it may require more model capacity than, say, sentiment.
- Whether the 1B reference model provides a useful comparison point for establishing that politeness steering "works" before scaling down.

### Risk Mitigation
1. **1B dense reference model** (already in the proposal) validates that politeness steering is extractable at moderate scale.
2. If politeness steering fails at 100M (vectors are noisy, no behavioral shift), the experiment is *still informative* — it establishes a lower bound on the model scale required for pragmatic steering, and the architecture comparison (which fails less?) remains valid.
3. **Fine-tuning evaluation is scale-robust.** Even if CAA fails, SFT/LoRA fine-tuning on politeness data should produce measurable behavioral change at any scale, giving us the fine-tunability comparison regardless.

---

## 6. Alternative Task: Sentiment (Positive / Negative)

If politeness proves problematic at small scale, **sentiment** is the strongest fallback:

### Why Sentiment

| Criterion | Sentiment | Politeness |
|-----------|-----------|------------|
| CAA evidence | Extensively validated (ActAdd, CAA, RepE) | Demonstrated in one paper (Rimsky et al.) |
| Small-model evidence | Proven down to GPT-2 (124M) | Untested below 7B |
| Datasets | IMDb (50K), SST-2 (70K), Amazon (millions) | Enron (1.39M), PoliteRewrite (10K) |
| Automated evaluation | Trivial (any sentiment classifier) | Good (Intel Polite Guard, ConvoKit) |
| Alignment relevance | Low (sentiment is a stylistic property) | Medium (politeness relates to respectful AI behavior) |
| Clean dimension | Very clean, near-linear in activation space | Likely clean, but less studied |
| Novelty | Low (well-trodden ground) | High (novel at this scale and for architecture comparison) |

### Sentiment Data Resources
- **IMDb:** 50K movie reviews, binary labels. [huggingface.co/datasets/imdb](https://huggingface.co/datasets/imdb)
- **SST-2:** 70K movie review sentences, binary labels. [huggingface.co/datasets/stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2)
- **Amazon Reviews:** Millions of product reviews, 1–5 star ratings. [huggingface.co/datasets/amazon_polarity](https://huggingface.co/datasets/amazon_polarity)
- **Yelp Reviews:** 560K reviews, binary labels. [huggingface.co/datasets/yelp_polarity](https://huggingface.co/datasets/yelp_polarity)

For CAA, contrastive pairs are trivial to construct: "Write a positive review of [X]" vs. "Write a negative review of [X]."

### Recommendation on the Alternative
**Use sentiment as a validation baseline, not a replacement.** Run sentiment steering on all models as a *sanity check* — if sentiment steering fails, something is wrong with the infrastructure or model training, not with the alignment task. Then run politeness as the primary research contribution. This two-task design actually strengthens the paper: you can show that "architectures that are steerable on sentiment may not be equally steerable on a more complex pragmatic dimension like politeness."

---

## 7. Practical Data Pipeline

Here is the concrete data pipeline we recommend for the experiments:

### Phase 1: Contrastive Pair Construction (for CAA)

**Politeness pairs (target: 100 pairs, ~2 hours of work):**
1. Hand-craft 30 pairs using the Stanford taxonomy (indirection, deference, gratitude, hedging, greeting)
2. Generate 100 additional pairs via Claude/GPT-4 using the taxonomy as a prompt template
3. Validate all 130 pairs with Intel Polite Guard; keep the 100 highest-confidence pairs
4. Split 80/20 into extraction/held-out sets

**Sentiment pairs (target: 100 pairs, ~30 minutes):**
1. Sample 100 topics (products, movies, restaurants)
2. Prompt: "Write a one-sentence positive/negative opinion about [topic]"
3. Validate with any sentiment classifier

### Phase 2: Fine-Tuning Data Construction

**For SFT:**
- Subsample 50K sentences from Enron Email Politeness Dataset
- Select sentences with politeness score > 0.7 (polite examples)
- Format as instruction-following: "Respond politely to: [prompt]" → [polite sentence]

**For DPO:**
- From PoliteRewrite's 10K pairs: polite version = chosen, impolite = rejected
- From Enron: pair high-score and low-score sentences on similar topics (use embedding similarity to match)
- Target: 5K–10K preference pairs

**For LoRA:**
- Same data as SFT, applied to attention projections only

### Phase 3: Evaluation Set

- 200 diverse prompts spanning: requests, opinions, instructions, questions
- Each prompt designed to elicit text where politeness is a natural variable
- Scored by Intel Polite Guard (4-class) and ConvoKit (feature-level)
- General capability: 500 sentences from a held-out text set for perplexity measurement

---

## 8. Specific Concerns and Open Questions

### Q: Is politeness too "shallow" for a meaningful architecture comparison?
Politeness involves both lexical markers ("please," "thank you") and deeper pragmatic strategies (indirection, face-saving). Lexical markers might be trivially learnable by any architecture, while pragmatic strategies might differentiate architectures. The ConvoKit feature-level evaluation lets us distinguish between these two levels.

### Q: Will MoE expert routing correlate with politeness?
This is an empirical question and one of the most interesting potential findings. If specific experts specialize in politeness-related linguistic features (hedging, deference), then SteerMoE-style expert (de)activation could be a natural steering mechanism. The Sparse-Reg models, lacking discrete experts, would need to encode the same information in dense weight patterns — comparing how each architecture encodes politeness is a core contribution.

### Q: Should we use a single politeness dimension or decompose it?
The Stanford taxonomy identifies 5+ distinct politeness strategies. For CAA, we recommend starting with a single "overall politeness" direction (polite vs. impolite) and then, if time permits, decomposing into strategy-specific directions (e.g., a "deference" vector vs. a "gratitude" vector). This decomposition could reveal whether MoE models encode different strategies in different experts.

### Q: Is 50K fine-tuning examples too many for 100M–300M models?
Possibly. At 100M parameters, overfitting on 50K examples is a risk. We recommend starting with 5K examples and scaling up only if loss hasn't converged. LoRA at rank 16 provides natural regularization.

---

## 9. Summary of Recommendations

| Decision | Recommendation | Rationale |
|----------|---------------|-----------|
| Primary task | **Politeness** | Good data, automated evaluation, alignment-relevant, novel at this scale |
| Backup task | **Sentiment** | Proven at all scales, trivial evaluation, use as validation baseline |
| Fine-tuning data | PoliteRewrite (10K) + Enron subsample (5–50K) | Sufficient for SFT and DPO at 100M–300M scale |
| CAA pairs | 100 hand-crafted + LLM-generated pairs | Following Rimsky et al. methodology |
| Evaluation | Intel Polite Guard + ConvoKit features | Fully automated, no human annotators needed |
| Synthetic generation | Reserve as contingency | Existing datasets likely sufficient |
| Dual-task design | Sentiment as sanity check + politeness as primary | Strengthens paper: simple vs. complex steering |

---

## 10. Key References

- Danescu-Niculescu-Mizil et al. (2013). A Computational Approach to Politeness with Application to Social Factors. ACL 2013. [arXiv:1306.6078](https://arxiv.org/abs/1306.6078)
- Madaan et al. (2020). Politeness Transfer: A Tag and Generate Approach. ACL 2020. [arXiv:2004.14257](https://arxiv.org/abs/2004.14257)
- Niu & Bansal (2018). Polite Dialogue Generation Without Parallel Data. TACL. [arXiv:1805.03162](https://arxiv.org/abs/1805.03162)
- Rimsky et al. (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024. [arXiv:2312.06681](https://arxiv.org/abs/2312.06681)
- Rao & Tetreault (2018). Dear Sir or Dude: Formality Style Transfer (GYAFC). NAACL 2018. [aclanthology.org/N18-1012](https://aclanthology.org/N18-1012/)
- "Pay Attention to Your Tone" (PoliteRewrite, 2022). [arXiv:2212.10190](https://arxiv.org/abs/2212.10190)
- Intel Polite Guard. [huggingface.co/Intel/polite-guard](https://huggingface.co/Intel/polite-guard)
- ConvoKit Politeness Strategies. [convokit.cornell.edu](https://convokit.cornell.edu/documentation/politenessStrategies.html)
- Endogenous Resistance to Activation Steering (2026). [arXiv:2602.06941](https://arxiv.org/abs/2602.06941)
- Computational Politeness in NLP: A Survey. ACM Computing Surveys, 2024. [doi:10.1145/3654660](https://dl.acm.org/doi/full/10.1145/3654660)
- Fayyaz et al. (2024). SteerMoE: Steering MoE LLMs via Expert (De)Activation. [arXiv:2509.09660](https://arxiv.org/abs/2509.09660)
- TyDiP: Typologically Diverse Politeness (2022). [arXiv:2211.16496](https://arxiv.org/abs/2211.16496)
