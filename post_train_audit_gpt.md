# Post-Train Module Audit

Date: 2026-03-06

Scope: `post_train_open_models/` in the current workspace state, including local uncommitted edits already present in the tree.

## Method

I read the design docs (`post_train_open_models/implementation_design_final.md`, `post_train_open_models/CODE_STRUCTURE.md`), traced the code paths in `src/` and `scripts/`, inspected current configs/tests/logs, and ran a small set of local checks:

- `./.venv/bin/python -m pytest tests -q` inside `post_train_open_models/` -> `32 passed`
- `./.venv/bin/python scripts/train_sft.py --cfg job` -> Hydra composition works in the current tree
- `./.venv/bin/python scripts/train_dpo.py --cfg job` -> Hydra composition works, but still composes the SFT defaults unless explicitly overridden
- `./.venv/bin/python scripts/prepare_data.py` -> fails immediately with `ImportError`
- `find post_train_open_models/outputs -maxdepth 4 -type f` -> current outputs contain Hydra run metadata and `sft.log` files, but no saved adapter checkpoints

Environment observed from the local venv:

- `trl==0.23.0`
- `transformers==4.57.2`
- `peft==0.18.1`
- `datasets==4.6.1`

## Intended Design

The intended experiment is a multi-phase pipeline:

1. Phase 0 validates models and prepares datasets.
2. Phase 1 runs SFT across dense and MoE models.
3. Phase 4 runs DPO on the best SFT checkpoints.
4. Evaluation, steering, diagnostics, and statistical analysis compare MoE vs dense post-training behavior.

The design assumes:

- task metrics such as politeness score and recommendation accuracy are produced consistently,
- those metrics are available for checkpoint selection and downstream analysis,
- datasets are prompt-conditioned in the way the experiment claims,
- the pipeline can be reproduced from configs and scripts without manual glue code.

## Overall Verdict

The module does not currently work end-to-end as originally designed.

What is present:

- model loading,
- LoRA target resolution,
- router parameter discovery,
- MoE routing diagnostics hooks,
- steering hook infrastructure,
- some evaluation/analysis scaffolding,
- helper-level unit tests.

What is missing or broken:

- the cross-phase metric and artifact contract,
- a working Phase 0 data-prep path,
- a task-faithful politeness SFT dataset,
- a prompt-conditioned DPO dataset,
- a complete recommendation evaluation path,
- a trustworthy checkpoint-selection and statistical-analysis path.

In practice, the codebase currently looks like a partially integrated research scaffold, not a finished experiment pipeline.

## Phase Status

| Phase | Intended role | Current status | Verdict |
|---|---|---|---|
| 0 | validate models + prepare data | model validation exists; data prep script is stale and fails | broken |
| 1 | SFT | trainer path exists, but best-model metric plumbing is not wired correctly | not experiment-ready |
| 2 / 4 | DPO | trainer path exists, but config defaults, dataset semantics, and eval plumbing are wrong | not experiment-ready |
| Eval | task metrics + alignment tax | standalone scripts exist but do not feed the rest of the pipeline | disconnected |
| Steering | CAA + expert steering | core hook logic is good; data sourcing is weak/inconsistent | partial |
| Diagnostics | routing / utilization / loss landscape | only partial post-hoc diagnostics are implemented | partial |
| Analysis | checkpoint selection + statistics | relies on metrics/tags that the pipeline never produces | broken |

## Confirmed Findings

### 1. The training/evaluation/checkpoint-selection loop has no working metric contract

This is the single largest structural problem.

Evidence:

- `post_train_open_models/configs/task/politeness_sft.yaml:4` sets `primary_metric: "eval/politeness_score"`.
- `post_train_open_models/configs/task/recommendation_sft.yaml:4` sets `primary_metric: "eval/rec_accuracy"`.
- `post_train_open_models/src/training/sft.py:70-94` passes that value directly into `SFTConfig(metric_for_best_model=...)` and sets `load_best_model_at_end=True`.
- `post_train_open_models/src/training/sft.py:96-117` never supplies `compute_metrics` and never calls the local eval scripts.
- `transformers` will raise if `metric_for_best_model` is absent from eval metrics; see `post_train_open_models/.venv/lib/python3.11/site-packages/transformers/trainer.py:3283-3295`.

Why this matters:

- the trainer will only have default eval metrics such as `eval_loss`,
- the configured best-model metric is not only absent, it is named in a format (`eval/...`) that `transformers` does not normalize correctly,
- even if the trainer reached evaluation, best-checkpoint selection is misconfigured by construction.

Impact:

- SFT cannot work "as designed" with automatic best-checkpoint tracking,
- downstream scripts that expect `eval/politeness_score` or `eval/rec_accuracy` in W&B summaries have no reliable producer.

### 2. Standalone evaluation is disconnected from W&B and from the training loop

Evidence:

- `post_train_open_models/scripts/run_eval.py:20-76` writes JSON results locally and never logs them to W&B.
- `post_train_open_models/scripts/select_best_checkpoint.py:27-113` expects task metrics to be present in W&B run summaries.
- `post_train_open_models/scripts/run_analysis.py:22-43` also reads W&B summaries as the canonical results source.

Why this matters:

- task evaluation exists only as a side script,
- checkpoint selection and final analysis are scraping a data source that the rest of the module never populates,
- the pipeline has no canonical experiment record.

Impact:

- selection, analysis, and any "best checkpoint" story are currently built on missing data.

### 3. `select_best_checkpoint.py` filters for SFT runs using a tag that SFT runs never emit

Evidence:

- `post_train_open_models/src/training/sft.py:34-39` initializes W&B with tags from `configs/config.yaml`.
- `post_train_open_models/configs/config.yaml:14-17` defines tags as model/task/lora/router only.
- `post_train_open_models/scripts/select_best_checkpoint.py:37-39` filters W&B runs with `tags in ["sft"]`.

Why this matters:

- even if SFT runs finished and logged useful metrics, the selection script would not find them using its current filter.

Impact:

- Phase 3.5 cannot work as written.

### 4. `prepare_data.py` is stale and fails immediately

Evidence:

- `post_train_open_models/scripts/prepare_data.py:29-32` imports `load_enron_high_politeness` and calls `load_intel_polite_guard(label="Polite")`.
- `post_train_open_models/src/data/politeness.py:17-60` does not define `load_enron_high_politeness`, and its loader takes `labels`, not `label`.
- Running `./.venv/bin/python scripts/prepare_data.py` currently raises `ImportError: cannot import name 'load_enron_high_politeness'`.

Why this matters:

- Phase 0 is supposed to be the gate before training,
- the current script cannot even start the advertised data-prep flow.

Impact:

- the dataset-preparation phase is broken,
- recommendation test data and ranking candidates are not prepared at all despite the script header claiming they are.

### 5. The current politeness SFT dataset does not match the original experiment design

Evidence:

- `post_train_open_models/src/data/politeness.py:1-6` says the SFT data is Intel-only.
- `post_train_open_models/src/data/politeness.py:22-23` selects only Intel polite labels.
- `post_train_open_models/src/data/politeness.py:46-49` maps each example to:
  - prompt: `Respond politely to the following: {context}`
  - target text appended immediately after that same context.
- The latest observed training log shows exactly this loader path and no Enron contribution: `post_train_open_models/outputs/2026-03-06/21-56-34/sft.log:2-4`.

Why this matters:

- the design docs describe a broader politeness data construction,
- the current implementation no longer creates a prompt-conditioned rewrite dataset,
- it instead teaches the model to model a synthetic prompt followed by the already-polite example itself.

Impact:

- the training objective is materially different from the designed task,
- any conclusions about "post-training for politeness" will be hard to interpret against the original proposal.

### 6. The DPO dataset is not explicitly prompt-conditioned

Evidence:

- `post_train_open_models/src/data/dpo_pairs.py:75-79` and `:101-106` emit rows with `chosen`, `rejected`, and `source`, but no `prompt`.
- TRL's DPO trainer will implicitly call `maybe_extract_prompt`; see `post_train_open_models/.venv/lib/python3.11/site-packages/trl/trainer/dpo_trainer.py:627-646`.

Why this matters:

- the DPO rows are full alternative texts, not explicit prompt-completion pairs,
- for many of these examples there is no meaningful shared prompt prefix to recover,
- the optimization target collapses toward unconditional or weakly conditioned style preference rather than task-conditioned preference learning.

Impact:

- DPO is not faithfully implementing the designed politeness-preference stage.

### 7. Intel label handling is internally inconsistent, which likely zeros out DPO/steering augmentation

Evidence:

- `post_train_open_models/src/data/politeness.py:22` filters Intel labels using lowercase values: `["polite", "somewhat polite"]`.
- `post_train_open_models/src/data/politeness.py:56-60` uses lowercase `"impolite"`.
- `post_train_open_models/src/data/dpo_pairs.py:92-106` uses uppercase `"Polite"` / `"Impolite"`.
- `post_train_open_models/src/data/steering_pairs.py:85-95` also uses uppercase `"Polite"` / `"Impolite"`.
- The latest run artifact confirms the lowercase SFT filter returns 40k examples: `post_train_open_models/outputs/2026-03-06/21-56-34/sft.log:3`.

Assessment:

- this is very likely a real bug, not just style drift,
- the same dataset cannot be reliably consumed with both schemas at once.

Impact:

- Intel DPO pairs are likely empty or badly reduced,
- steering augmentation is likely empty or badly reduced,
- the module silently drifts away from its intended data volume and behavior.

### 8. The DPO entrypoint does not default to DPO-specific config

Evidence:

- `post_train_open_models/configs/config.yaml:1-7` defaults to `task: politeness_sft` and `training: sft`.
- `post_train_open_models/src/training/dpo.py:28-29` uses the same root config without forcing DPO defaults.
- `post_train_open_models/CODE_STRUCTURE.md:20-21` documents a DPO command that overrides only `task=politeness_dpo`, not `training=dpo`.

Why this matters:

- a user following the documented DPO command will still inherit the SFT training group unless they manually add `training=dpo`,
- `scripts/train_dpo.py --cfg job` in the current tree confirms that the unmodified root composition is still SFT-shaped.

Impact:

- the DPO entrypoint is easy to run incorrectly,
- documented usage does not match actual composition rules.

### 9. Recommendation evaluation is incomplete and partially invalid

Evidence:

- `post_train_open_models/scripts/run_eval.py:60-63` expects a disk dataset at `data/recommendation_test`.
- `post_train_open_models/scripts/prepare_data.py:21-90` never creates that dataset.
- `post_train_open_models/scripts/run_eval.py:60-63` only calls `evaluate_binary_accuracy`; it never runs ranking metrics.
- `post_train_open_models/src/data/recommendation.py:171-176` derives the positive ranking candidate by `row["text"].split('"')[1]`, which will return the first quoted history title, not the held-out candidate.
- `post_train_open_models/src/evaluation/recommendation_eval.py:87-89` breaks ranking ties using the ground-truth label itself.

Why this matters:

- the recommendation eval path is not fully wired,
- the ranking dataset generator extracts the wrong positive item,
- the ranking metric implementation can overstate quality by letting the label resolve model-score ties.

Impact:

- the recommendation side of the experiment is not trustworthy in its current form.

### 10. Analysis logic does not implement the designed statistical procedure

Evidence:

- `post_train_open_models/src/analysis/statistics.py:14-29` uses Wilcoxon signed-rank, which assumes paired observations.
- `post_train_open_models/scripts/run_analysis.py:54-71` simply appends all MoE and dense scores into flat lists with no pairing by config or seed.
- `post_train_open_models/scripts/run_analysis.py:90-93` uses `max(0, 0.5 - mmlu)` as a placeholder alignment-tax baseline.
- `post_train_open_models/scripts/run_analysis.py:105-124` collapses results by model name only, losing config-level distinctions.

Why this matters:

- the current analysis is not just incomplete; parts of it are statistically invalid for the stated test,
- the Pareto frontier is built on a hardcoded fake base score,
- cross-task analysis is done at the wrong level of aggregation.

Impact:

- even if training/eval succeeded, the current analysis code would not support defensible claims.

### 11. Alignment-tax evaluation is likely infeasible for the largest QLoRA models

Evidence:

- `post_train_open_models/src/evaluation/alignment_tax.py:42-49` always calls `lm_eval` with `dtype=bfloat16`.
- there is no 4-bit, quantized, or device-map-aware path in that CLI construction.

Why this matters:

- loading a 30B Qwen MoE base model in bf16 plus adapter is likely beyond a single 48 GB A40 budget,
- this contradicts the project's own QLoRA/4-bit strategy for the largest models.

Impact:

- the alignment-tax stage is at high risk of failing on exactly the models that motivate the experiment.

This is a high-confidence implementation risk rather than a locally reproduced runtime failure.

### 12. Diagnostics are partial and not tied to the real experiment datasets

Evidence:

- `post_train_open_models/scripts/run_diagnostics.py:47-75` computes router diagnostics from three hard-coded dummy prompts.
- it imports `compute_loss_landscape` but never uses it (`post_train_open_models/scripts/run_diagnostics.py:17`).

Why this matters:

- these diagnostics are not running on the actual validation or evaluation distribution,
- one of the named diagnostics is effectively stubbed out.

Impact:

- diagnostic outputs are illustrative only, not experiment-grade.

## Important Risk That Is Not Yet Directly Reproduced

### QLoRA router strategies for 4-bit MoE models are not convincingly implemented

Evidence:

- `post_train_open_models/src/models/loader.py:36-51` applies PEFT LoRA and then toggles router `requires_grad` through `configure_router`.
- there is no `prepare_model_for_kbit_training` call and no separate adapter mechanism for router weights.

Concern:

- for quantized QLoRA models, simply toggling `requires_grad` on base router weights may not give a valid trainable path for the intended frozen/unfrozen/staged router ablations.

Assessment:

- I did not reproduce this directly because it would require a real model load and training step on the target hardware,
- but it is a serious design risk for the main MoE condition and should be verified early in any refactor.

## What Looks Solid

These areas are materially stronger than the rest of the module:

- router parameter identification and Mixtral/Qwen naming coverage in `src/models/router_config.py`
- LoRA target resolution for standard vs Mixtral-style FFN naming in `src/models/lora_targets.py`
- residual-stream hook registration and PEFT unwrapping in `src/steering/hooks.py`
- helper-level test coverage for router config, LoRA targets, steering hooks, and sentiment-pair generation

These pieces are not enough to make the experiment runnable, but they are a good base to keep during refactoring.

## Current Test Signal

- `./.venv/bin/python -m pytest tests -q` passes (`32 passed`)
- that suite is heavily concentrated on helper logic
- there are no meaningful smoke tests for:
  - `scripts/prepare_data.py`
  - `scripts/run_eval.py`
  - `scripts/select_best_checkpoint.py`
  - `scripts/run_analysis.py`
  - end-to-end SFT
  - end-to-end DPO

So the current green test signal should be interpreted as "small utility functions are coherent", not "the module works."

## Final Assessment

As of the current workspace state, `post_train_open_models/` is not functioning correctly for the full experiment it was designed to run.

The strongest failure mode is not one isolated bug. It is that the phases do not share a stable contract for:

- dataset schemas,
- metric names,
- run typing,
- artifact locations,
- and result logging.

Because of that, the module cannot currently support a faithful MoE-vs-dense post-training study from data preparation through checkpoint selection and final analysis.

The right next move is a contract-first refactor, not incremental patching of individual scripts in isolation.
