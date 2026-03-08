# Post-Train Refactor Plan

Date: 2026-03-06

This plan assumes the goal is not a cosmetic cleanup. The goal is to make `post_train_open_models/` actually runnable as a research pipeline and to preserve the original experiment intent where possible.

## Refactor Objective

Restore the module so that a single operator can:

1. prepare data,
2. run SFT,
3. run DPO on selected checkpoints,
4. run evaluation/steering/diagnostics,
5. produce trustworthy comparison outputs for MoE vs dense.

## Guiding Rules

1. Stabilize contracts before changing implementation details.
2. Prefer explicit local artifacts over implicit W&B scraping.
3. Keep phase boundaries strict: data prep, training, eval, selection, analysis.
4. Make every phase independently smoke-testable with tiny fixtures.
5. Do not keep legacy script behavior if it conflicts with the experimental design.

## Recommended Execution Order

### Phase 1: Freeze Contracts and Add a Minimal Fixture Harness

Do this first. Everything else depends on it.

#### Deliverables

- a short contract document for canonical schemas
- tiny local fixture datasets for SFT, DPO, recommendation binary eval, recommendation ranking eval
- one shared experiment metadata schema

#### Required contracts

Define and enforce these shapes:

- SFT example:
  - `prompt`
  - `completion`
  - `text` only if explicitly needed by TRL preprocessing
  - `task`
  - `source`
  - `split`
- DPO example:
  - `prompt`
  - `chosen`
  - `rejected`
  - `source`
  - `pair_id`
- Recommendation binary eval example:
  - `prompt`
  - `label`
  - `user_id`
  - `candidate`
- Recommendation ranking eval example:
  - `user_id`
  - `prompt`
  - `candidate`
  - `label`
  - `history`
- Run metadata:
  - `run_type` (`sft`, `dpo`, `eval`, `steering`, `diagnostics`, `analysis`)
  - `model.name`
  - `task.name`
  - `lora.name`
  - `router.name`
  - `seed`
  - `adapter_path`
  - `base_model_id`
  - `config_id`

#### Files to touch first

- `post_train_open_models/src/data/`
- `post_train_open_models/scripts/prepare_data.py`
- `post_train_open_models/tests/`

#### Acceptance criteria

- every loader can emit the canonical schema on a tiny local fixture without network access
- the fixture tests run in CI-like mode
- no later phase relies on parsing strings to recover structured fields

### Phase 2: Repair Data Preparation and Remove Schema Drift

Once the contracts are fixed, rebuild the data layer around them.

#### 2.1 Politeness SFT

Decide which of these is the real intended task:

- prompt-conditioned politeness rewriting/instruction following
- unconditional polite-style continuation

The design documents imply the first one. Implement that explicitly.

#### Concrete changes

- rewrite `src/data/politeness.py` so it produces `prompt` and `completion`
- remove the current self-copy format:
  - current behavior is effectively `instruction + original polite text`
  - replace it with a prompt-conditioned target
- normalize Intel label handling once in one place
- if Enron is part of the intended design, reintroduce it through an explicit transform rather than ad hoc concatenation

#### 2.2 Politeness DPO

Rebuild `src/data/dpo_pairs.py` so each row has an explicit `prompt`.

#### Concrete changes

- stop relying on TRL implicit prompt extraction
- use matched pairs only when both sides answer the same prompt or the same source utterance
- centralize label normalization for Intel data
- make Intel pair construction semantic, not index-aligned
- persist a manifest that records how each pair was constructed

#### 2.3 Recommendation data

Repair the recommendation pipeline so it can support both training and evaluation.

#### Concrete changes

- make `load_recommendation_sft_data()` return or persist enough structure to build ranking candidates without reparsing `text`
- store `candidate` explicitly instead of trying to recover it from quoted strings
- generate and persist:
  - train split
  - validation split
  - binary eval set
  - ranking eval set
- stop using `text.split('"')[1]`

#### 2.4 `prepare_data.py`

Rewrite `scripts/prepare_data.py` after the loaders are fixed.

#### Concrete changes

- remove stale imports
- make the script prepare all advertised datasets
- write a machine-readable manifest describing saved paths and schema versions
- make path handling explicit and independent of caller CWD

#### Acceptance criteria

- `./.venv/bin/python scripts/prepare_data.py` runs successfully on fixtures
- the script emits a complete manifest with all required dataset paths
- there are tests for label normalization and schema validation

### Phase 3: Split SFT and DPO Entrypoint Defaults

Do not keep one ambiguous root config for both stages.

#### Recommended structure

Use separate top-level configs:

- `configs/config_sft.yaml`
- `configs/config_dpo.yaml`
- optionally `configs/config_eval.yaml`

Keep shared groups, but make the entrypoints stage-specific.

#### Concrete changes

- point `train_sft.py` to the SFT root config
- point `train_dpo.py` to the DPO root config
- make the documented commands correct without hidden required overrides
- add `run_type` to config and W&B tags

#### Acceptance criteria

- `scripts/train_sft.py --cfg job` shows SFT task/training by default
- `scripts/train_dpo.py --cfg job` shows DPO task/training by default
- the quickstart docs no longer omit required overrides

### Phase 4: Rebuild the Training-to-Evaluation Contract

This is the most important implementation phase.

#### 4.1 Normalize metric names

Use trainer-friendly metric ids:

- `politeness_score`
- `rec_accuracy`
- `hit_at_1`
- `hit_at_5`
- `ndcg_at_10`

Let the trainer create `eval_*` forms naturally.

Do not use `eval/...` as the `metric_for_best_model` input.

#### 4.2 Integrate task evaluation into training

Recommended approach:

- implement explicit evaluation callbacks or trainer-side hooks that call the local task evaluators
- log those metrics into both trainer metrics and W&B

Why this approach:

- `compute_metrics` alone is awkward for generation-heavy task eval
- a callback keeps the task-specific logic in local modules

#### Concrete changes

- SFT:
  - compute task metrics at each eval point
  - set `metric_for_best_model` to a real emitted metric
- DPO:
  - do the same
  - decide whether best-model selection matters during DPO or only final eval does

#### 4.3 W&B logging rules

Standardize these fields on every run:

- `run_type`
- `config_id`
- `stage`
- `adapter_path`
- task metrics
- phase-specific artifacts

#### Acceptance criteria

- an SFT smoke run completes with `load_best_model_at_end=True`
- the emitted eval metric exists in trainer metrics and W&B
- a DPO smoke run does the same

### Phase 5: Resolve the QLoRA/MoE Router Strategy Question Explicitly

This needs an early yes/no answer because it affects the main ablation.

#### Decision to make

Can 4-bit QLoRA runs genuinely support:

- `router=frozen`
- `router=unfrozen`
- `router=staged`

with trainable base router weights on the target hardware and libraries?

#### Recommended process

1. make a tiny reproducible probe script
2. inspect parameter types and `requires_grad`
3. run one backward pass for Qwen3 MoE under each router mode
4. confirm gradients exist where expected

#### If unsupported

Do not keep fake support in config space.

Instead:

- restrict quantized MoE models to `router=frozen`, or
- implement a valid alternative such as a router-specific adapter mechanism, or
- move those ablations to bf16-only models

#### Acceptance criteria

- this support matrix is explicit in config validation
- unsupported combinations fail fast with a clear error

### Phase 6: Repair Standalone Evaluation

After training emits canonical metrics, fix the standalone scripts so they agree with the same contract.

#### 6.1 Politeness evaluation

Concrete changes:

- score generated completions, not prompt+completion concatenations
- verify class-id mapping for the Intel scorer instead of assuming index `1`
- optionally preserve per-example outputs for auditability

#### 6.2 Recommendation evaluation

Concrete changes:

- load the prepared binary and ranking manifests, not a guessed disk path
- run both binary and ranking eval
- rank candidates using model scores or log-probabilities, not yes/no plus gold-label tie-breaking
- never use labels to break ties in predicted rankings

#### 6.3 Alignment tax

Concrete changes:

- remove the hardcoded placeholder baseline
- evaluate the base model explicitly and store those results
- add a quantized path for large QLoRA models, or mark required hardware clearly
- standardize the output schema with the rest of the pipeline

#### Acceptance criteria

- `run_eval.py` can run on fixtures and on a smoke checkpoint
- ranking metrics are computed from model outputs only
- alignment tax equals measured base minus measured finetuned scores

### Phase 7: Rebuild Checkpoint Selection

Only do this after Phases 4 and 6.

#### Concrete changes

- query W&B or local manifests by `run_type=sft`, not by a missing `sft` tag convention
- select checkpoints using actual emitted task metrics
- keep config identity intact:
  - model
  - task
  - lora
  - router
  - aux-loss setting
  - seed
- when generating DPO sweep configs, carry forward the selected SFT config context rather than falling back to root defaults

#### Recommended output

Write a machine-readable manifest like:

- `best_sft_checkpoints.json`
- each row includes:
  - `config_id`
  - `adapter_path`
  - `task_metric`
  - `lora`
  - `router`
  - `aux_loss_coef`
  - `seed`

#### Acceptance criteria

- the selection script finds the intended runs
- generated DPO configs are self-contained and stage-correct

### Phase 8: Rebuild Diagnostics and Steering Around Real Data

Do this after the data layer and evaluation contracts are fixed.

#### Steering

Concrete changes:

- normalize Intel labels in one place
- persist steering pairs during Phase 2
- ensure augmentation actually contributes examples
- store baseline and steered outputs together
- make evaluation prompts configurable and versioned

#### Diagnostics

Concrete changes:

- run diagnostics on actual validation/eval prompts, not three hard-coded dummy strings
- either implement loss landscape fully or remove it from the public design docs
- log diagnostics with the same `config_id` / artifact contract as training

#### Acceptance criteria

- steering datasets are reproducible and non-empty
- diagnostic outputs can be joined to the corresponding training run deterministically

### Phase 9: Rebuild Statistical Analysis on Joined Experiment Records

Do not scrape loosely structured W&B summaries and hope they line up.

#### Recommended data source

Create a canonical experiment table:

- one row per `(stage, config_id, seed)`
- include:
  - model family
  - dense vs MoE
  - task
  - lora
  - router
  - aux loss
  - SFT metrics
  - DPO metrics
  - alignment-tax metrics
  - artifact paths

#### Concrete changes

- pair observations explicitly before running Wilcoxon
- separate SFT and DPO analyses unless there is a principled reason to combine them
- compute Pareto frontiers from actual alignment-tax deltas
- compute cross-task correlations at config level, not model-name-only level

#### Acceptance criteria

- every statistical comparison can name the exact paired rows it uses
- no placeholder baselines remain
- rerunning analysis from saved artifacts reproduces the same output

### Phase 10: Expand Test Coverage From Helpers to Pipeline Smoke Tests

Current helper tests are useful but insufficient.

#### Add these tests

- data schema tests:
  - SFT politeness schema
  - DPO schema with explicit prompt
  - recommendation ranking schema
- config smoke tests:
  - SFT root config
  - DPO root config
  - invalid config combinations fail fast
- script smoke tests on fixtures:
  - `prepare_data.py`
  - `run_eval.py`
  - `select_best_checkpoint.py`
  - `run_analysis.py`
- trainer smoke tests:
  - one tiny dense SFT run
  - one tiny DPO run

#### GPU-only checks

Keep a separate manual or scheduled smoke suite for:

- one quantized dense path
- one quantized MoE path
- one bf16 MoE path

#### Acceptance criteria

- a contributor can tell whether the pipeline is broken without launching a full real-model run

## Ordering Dependencies

Do not change the order below unless there is a strong reason.

1. Phase 1: contracts and fixtures
2. Phase 2: data prep
3. Phase 3: entrypoint defaults
4. Phase 4: training/eval contract
5. Phase 5: router-strategy feasibility decision
6. Phase 6: standalone eval
7. Phase 7: checkpoint selection
8. Phase 8: steering and diagnostics
9. Phase 9: statistics and analysis
10. Phase 10: full smoke coverage

Reason:

- later phases currently fail mainly because earlier phases do not emit stable artifacts or metrics,
- fixing analysis before fixing the data and logging contracts would just move broken assumptions around.

## Suggested Work Breakdown by PR

### PR 1: Contracts and data fixtures

- add canonical schemas
- add fixture datasets
- add failing smoke tests that define expected behavior

### PR 2: Data layer repair

- fix politeness SFT
- fix DPO data
- fix recommendation data
- rewrite `prepare_data.py`

### PR 3: Config and training contract

- split SFT/DPO root configs
- normalize metric names
- add W&B run typing
- integrate task eval into training

### PR 4: QLoRA router feasibility and model-loading cleanup

- validate support matrix
- enforce or implement supported router behavior
- clean up loader assumptions

### PR 5: Standalone eval, selection, diagnostics

- fix `run_eval.py`
- fix `select_best_checkpoint.py`
- fix `run_diagnostics.py`
- connect outputs to canonical manifests

### PR 6: Analysis rebuild

- build joined experiment table
- repair stats
- repair Pareto and cross-task analysis

### PR 7: Steering polish and full smoke coverage

- fix steering data augmentation
- add baseline/steered comparisons
- complete smoke/integration tests

## Definition of Done

The refactor is complete only when all of the following are true:

- `prepare_data.py` runs and produces every advertised dataset artifact
- SFT can complete a smoke run and select a best checkpoint using a real task metric
- DPO can complete a smoke run with stage-correct defaults
- `run_eval.py` produces canonical metrics and logs them consistently
- `select_best_checkpoint.py` finds real SFT runs and generates self-consistent DPO configs
- `run_analysis.py` operates on actual paired experiment records with no placeholder baselines
- a small end-to-end fixture pipeline passes automatically

## Bottom Line

The fastest path is not to patch individual failures one by one. The fastest path is:

1. lock down schemas,
2. repair data prep,
3. repair the training/eval/logging contract,
4. then rebuild selection and analysis on top of those stable outputs.

If you try to do it in the opposite order, you will keep re-implementing downstream scripts against moving upstream behavior.
