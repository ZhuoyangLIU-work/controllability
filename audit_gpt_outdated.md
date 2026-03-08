# Findings

**High**: SFT best-checkpoint selection is wired to metrics the trainer never computes. `sft.py` (line 71) sets `metric_for_best_model` from task configs, but neither SFT path supplies `compute_metrics`, so evaluation only has trainer-native metrics like loss. `politeness_sft.yaml` (line 4) `recommendation_sft.yaml` (line 4) Local transformers raises when that metric is missing. `trainer.py` (line 3283)

**High**: Phase 3.5 checkpoint selection cannot work with the way runs are currently recorded. `select_best_checkpoint.py` (line 37) filters W&B runs by an "sft" tag and reads `eval/politeness_score` from `run.summary`, but SFT runs are tagged only with arch/task/lora/router. `config.yaml` (line 14) `sft.py` (line 34) The separate eval script only writes JSON to disk and never syncs those task metrics back to W&B. `run_eval.py` (line 70)

**High**: The current data layer is internally inconsistent, and Phase 0 already fails locally. `politeness.py` (line 17) was migrated to Intel-only politeness data, but `prepare_data.py` (line 29) still imports the removed `load_enron_high_politeness()` and old `load_intel_polite_guard(label=...)` interface. I reproduced that by running `./.venv/bin/python scripts/prepare_data.py`, which failed with `ImportError`. DPO is still on the old path and still depends on Enron. `dpo_pairs.py` (line 47)

**High**: Recommendation evaluation is not wired end-to-end. `run_eval.py` (line 60) expects a cached `data/recommendation_test` dataset, but `prepare_data.py` (line 1) never creates or saves any recommendation dataset or ranking candidates despite claiming it does. The recommendation branch therefore cannot be evaluated as designed.

**High**: The DPO dataset does not encode a shared prompt, so Experiment 3 is not the intended prompt-conditioned preference tuning. `dpo_pairs.py` (line 75) constructs only `chosen`/`rejected` full sentences; `dpo.py` (line 81) feeds them directly to TRL. Local TRL extracts an implicit prompt by longest common prefix, which will usually be empty for these pairs. `data_utils.py` (line 393)

**High**: Phase 6 analysis does not implement the designed measurements. `run_analysis.py` (line 83) computes alignment tax as `max(0, 0.5 - mmlu)` instead of real base-vs-finetuned deltas, even though `alignment_tax.py` (line 78) already has the correct delta function. The same script collapses scores to model-level averages and then uses a paired Wilcoxon routine on MoE/dense score lists, which is not the preregistered config-matched comparison. `run_analysis.py` (line 56) `run_analysis.py` (line 105) `statistics.py` (line 14)

# Assessment

As currently checked out, `post_train_open_models` does not work correctly end-to-end as originally designed. The lower-level helper pieces look mostly coherent, and the local unit suite passes (32 passed), but that suite only covers fake-model helpers and placeholder data tests rather than the real training/eval handoffs. `test_data_loading.py` (line 1) `test_router_config.py` (line 1) `test_steering_hooks.py` (line 1)

The worktree is also dirty, and the March 6 logs reflect an older politeness loader than the current file, so I treated current source as authoritative and used the logs only as historical context. If you want, I can turn this into a concrete repair sequence and patch the module in dependency order.
