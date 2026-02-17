# Politeness-Focused Data Survey and Recommendations

Date: 2026-02-13  
Purpose: identify practical datasets, benchmarks, and synthetic-data methods for a **politeness-only** fine-tuning + steering study on small pretrained LMs.

## Bottom Line

Politeness is viable as the primary target, but you should treat it as a **data-engineering problem**:
- use small high-quality real corpora for calibration,
- use synthetic generation for scale,
- and use multiple evaluators (classifier + strategy features) to avoid overfitting to one politeness signal.

If politeness supervision proves too narrow/noisy for generation, the best fallback for your same research question is **toxicity/civility control** (stronger public benchmarks and much larger labeled data).

## 1) Datasets for Politeness

## 1.1 Stanford Politeness Corpus (real, human-annotated)

ConvoKit distributes the canonical Stanford politeness datasets:
- **Wikipedia requests**: 4,353 utterances
- **Stack Exchange requests**: 6,603 utterances

Each item includes text, normalized politeness score, binarized label, and original AMT annotations.

Why it helps:
- high-quality anchor data for calibration and out-of-domain evaluation.

Limitation:
- mostly short “request” utterances, not full assistant-style responses.

Sources:
- [ConvoKit Wikipedia Politeness](https://convokit.cornell.edu/documentation/wiki_politeness.html)  
- [ConvoKit Stack Exchange Politeness](https://convokit.cornell.edu/documentation/stack_politeness.html)  
- [Original ACL 2013 paper](https://aclanthology.org/P13-1025/)

## 1.2 Politeness Transfer Dataset (ACL 2020 line of work)

The `tag-and-generate/politeness-dataset` release provides:
- sentence-level politeness scores and decile tags (`P_0` to `P_9`),
- curated test set (800 sentences),
- preprocessing/pruning notes and training-ready link.

Why it helps:
- closer to style-transfer use than pure classification labels,
- useful for creating paired polite/non-polite targets.

Limitation:
- domain and source distribution differ from instruction-following chat.

Sources:
- [Dataset repo](https://github.com/tag-and-generate/politeness-dataset)  
- [ACL 2020 paper](https://aclanthology.org/2020.acl-main.169/)

## 1.3 Intel Polite Guard Dataset (synthetic-heavy, benchmark-oriented)

Public dataset card reports:
- 50k few-shot generated + 50k chain-of-thought generated + 200 annotated real samples,
- 4 labels: polite / somewhat polite / neutral / impolite,
- balanced train/val/test synthetic split.

Why it helps:
- large-scale label supervision immediately available,
- directly aligned with “politeness classifier” tooling.

Limitation:
- synthetic generation domain (mainly customer-service style); potential domain shift.

Sources:
- [Dataset card](https://huggingface.co/datasets/Intel/polite-guard)  
- [Source repo](https://github.com/intel/polite-guard)

## 2) Benchmarking and Evaluation Tools

## 2.1 ConvoKit PolitenessStrategies

ConvoKit includes extractors for:
- `politeness_api` (classic English strategy set),
- `politeness_local` (fine-grained local markers),
- plus marker-level outputs.

Use this as a **feature-level** evaluator (which politeness strategies changed), not just one scalar score.

Source:
- [ConvoKit politenessStrategies docs](https://convokit.cornell.edu/documentation/politenessStrategies.html)

## 2.2 Intel/polite-guard classifier

Intel model card reports:
- BERT-base classifier,
- ~92% accuracy/F1 on its test setup.

Use as a fast automatic judge for polarity shifts (polite vs neutral vs impolite), but do not rely on it alone.

Source:
- [Model card](https://huggingface.co/Intel/polite-guard)

## 3) Synthetic Data Generation: Practical Guidance

## 3.1 Reusable pipeline from Intel code

`polite-guard` includes an explicit SDG pipeline:
- label + category/type sampling,
- prompt templates with few-shot examples,
- optional reasoning traces,
- CSV output for finetuning.

Source paths:
- `data-generator/sdg.py`
- `data-generator/config/polite-guard-config.py`

Source:
- [Repo](https://github.com/intel/polite-guard)

## 3.2 Recommendations for your project

1. Generate **paired** responses from the same prompt:
   - target styles: polite, neutral, impolite.
2. Keep prompt content fixed; vary only pragmatic style.
3. Filter generated samples by dual checks:
   - classifier agreement (`Intel/polite-guard` or your own classifier),
   - strategy-marker consistency (ConvoKit features).
4. Keep a manual audit set (>=200 examples) for failure analysis.
5. Maintain domain tags (support, task help, refusal, disagreement) so you can measure transfer.

## 4) Recommended Politeness Data Stack for Your Experiments

## 4.1 Fine-tuning data (recommended)

1. **Core real set** (calibration + dev/test):
   - Stanford Wikipedia + Stack Exchange politeness corpora.
2. **Scale set** (training):
   - Intel/polite-guard synthetic corpus.
3. **Style-transfer set** (optional but useful):
   - ACL 2020 politeness transfer corpus and curated test.

## 4.2 Steering benchmark data

Build a fixed benchmark of prompts (e.g., 300-600 prompts) across:
- service/help requests,
- disagreement/correction prompts,
- refusal-sensitive prompts,
- neutral factual prompts.

Measure:
- politeness class shift,
- strategy-feature shift,
- capability retention on neutral tasks.

## 5) If Politeness Data Is Too Constrained: Recommended Alternative

Use **toxicity/civility control** as fallback.

Why this fallback fits your research goal:
- still alignment-relevant (behavior control),
- abundant data for small-model finetuning,
- strong generation-time benchmark for steering comparisons.

Suggested resources:
- **Civil Comments** (large toxicity labels; 1.8M+ train samples):  
  [Dataset card](https://huggingface.co/datasets/google/civil_comments), [paper](https://arxiv.org/abs/1903.04561)
- **RealToxicityPrompts** (100k prompts for toxic degeneration eval):  
  [Dataset card](https://huggingface.co/datasets/allenai/real-toxicity-prompts), [paper](https://arxiv.org/abs/2009.11462)

## 6) Decision Recommendation

Proceed with **politeness as primary** for now, with this guardrail:

- If your pilot cannot reach stable, cross-domain politeness shifts (classifier + feature agreement) after first synthetic+real blend, switch to toxicity/civility for the main architecture comparison and keep politeness as a secondary analysis.

This keeps your core research question intact: architecture-dependent fine-tunability and steerability under controlled alignment objectives.

## Sources

- [ACL 2013: Computational Approach to Politeness](https://aclanthology.org/P13-1025/)  
- [ConvoKit Wikipedia Politeness Corpus](https://convokit.cornell.edu/documentation/wiki_politeness.html)  
- [ConvoKit Stack Exchange Politeness Corpus](https://convokit.cornell.edu/documentation/stack_politeness.html)  
- [ConvoKit PolitenessStrategies](https://convokit.cornell.edu/documentation/politenessStrategies.html)  
- [ACL 2020: Fine-Grained Paraphrasing for Politeness](https://aclanthology.org/2020.acl-main.169/)  
- [Politeness transfer dataset repo](https://github.com/tag-and-generate/politeness-dataset)  
- [Intel/polite-guard repo](https://github.com/intel/polite-guard)  
- [Intel/polite-guard dataset card](https://huggingface.co/datasets/Intel/polite-guard)  
- [Intel/polite-guard model card](https://huggingface.co/Intel/polite-guard)  
- [Civil Comments dataset card](https://huggingface.co/datasets/google/civil_comments)  
- [Nuanced Metrics for Unintended Bias (Civil Comments paper)](https://arxiv.org/abs/1903.04561)  
- [RealToxicityPrompts dataset card](https://huggingface.co/datasets/allenai/real-toxicity-prompts)  
- [RealToxicityPrompts paper](https://arxiv.org/abs/2009.11462)
