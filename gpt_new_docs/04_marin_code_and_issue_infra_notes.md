# Marin Code and Issue Infra Notes (Concrete Extraction)

Date: 2026-02-13  
Method: direct read of Marin repo code under `/tmp/marin_repo_survey` plus public issue/report links.

## 1) Training and Resume Plumbing

### `experiments/simple_train_config.py`

Relevant fields for your 24h-resubmission workflow:
- `initialize_from_checkpoint_path`
- `reset_data_loader_on_init`
- `per_device_parallelism` (gradient accumulation control)
- `steps_per_export`, `steps_per_eval`, `steps_per_hf_export`
- optimizer knobs: `beta1`, `beta2`, `epsilon`, `max_grad_norm`, `warmup`, `decay`, `min_lr_ratio`, `lr_schedule`

### `experiments/defaults.py`

Key behavior:
- `default_train(...)` wires `SimpleTrainConfig` into `TrainLmConfig`/`TrainerConfig`.
- hard check against setting both HF init and checkpoint init.
- checkpointer configured with `save_interval=timedelta(minutes=10)` in this default path.
- explicit mention of special token axes for MoE in mesh config comments.
- `default_sft(...)` wraps `SimpleSFTConfig` and routes into `default_train`.

## 2) SFT Scaffolding

### `experiments/simple_sft_config.py`

SFT defaults include:
- `train_batch_size=128`
- `num_train_steps=10000`
- `learning_rate=5e-6`
- `max_seq_len=4096`
- `warmup=0.03`, `decay=0.0`, `lr_schedule="linear"`
- `steps_per_eval=1000`, `steps_per_checkpoint=1000`
- `z_loss_weight=0.0`
- `per_device_parallelism` for accumulation

### `experiments/README_sft.md`

Operational notes:
- points to `instruction_datasets.py` for dataset processing
- tokenizer/model compatibility emphasized
- example commands use Marin run wrappers

## 3) Small-Scale Model Templates (Directly Reusable)

### `experiments/llama.py`

Small model templates used by speedruns:
- `llama_150m`: 6 layers, `hidden_dim=512`, `intermediate_dim=1792`, heads/kv=8 (used as the 150M tier geometry)
- `llama_300m`: 12 layers, `hidden_dim=768`, `intermediate_dim=2688`, heads/kv=12

Optimizer sweep scripts mutate these to `max_seq_len=4096`.

## 4) MoE Code Surfaces

### `experiments/speedrun/custom_mixtral.py`

`MixtralConfig` exposes:
- `n_routed_experts`
- `num_experts_per_tok`
- `lbl_coef` (load balancing auxiliary coefficient)
- `rzl_coef` (router z-loss coefficient)
- `use_gmm` (grouped matmul mode)

Also includes FLOP and parameter accounting helpers.

### MoE speedrun examples

- `experiments/speedrun/pranshu_mixtral_moe_run.py`  
  300M-ish config with 8 experts, top-2, `hidden_dim=768`, `intermediate_dim=768`, 12 layers.

- `experiments/speedrun/moe_300m_activated/moe_300m_activated.py`  
  32 experts, top-4 activated, `hidden_dim=768`, `intermediate_dim=768`, 12 layers.

## 5) Optimizer Sweep Patterns (Issue #1290 context)

Files:
- `experiments/speedrun/cautious_llama_scaling/cautious_sweep.py`
- `experiments/speedrun/adamc_llama_scaling/adamc_sweep.py`
- `experiments/speedrun/adamh_llama_scaling/adamh_sweep.py`

Shared pattern:
- Chinchilla-style token budget encoded as `total_tokens = 20 * params`
- `num_train_steps = total_tokens / (batch_size * seq_len)`
- 150M/300M runs commonly use batch size 128 and seq len 4096 in these scripts; standardize campaign scale naming to 150M/300M.

Observed epsilon settings in these sweeps vary widely (`1e-15` to `1e-25`) depending on optimizer/size.

## 6) Slurm/Execution Layer

### `lib/marin/src/marin/run/slurm_run.py`

Provides:
- CLI wrapper for `sbatch` submission
- overridable `--slurm KEY VALUE` arguments
- default `time`, `mem`, `gres`, `cpus-per-task` values
- optional wait mode and log tailing

### `lib/marin/src/marin/execution/executor.py`

Executor DAG behavior:
- step versioning + output path hashing
- dependency-aware no-op reuse
- filesystem-based intermediate state
- status/lease mechanisms to avoid duplicate step execution

## 7) Issue/Report Signals to Carry into Your Study

1. **MoE vs dense tradeoff is wall-clock sensitive** ([#1183](https://github.com/marin-community/marin/issues/1183)).  
   Use both iso-active-FLOP and iso-time analyses.

2. **Optimizer epsilon/schedule sensitivity is real** ([#764](https://github.com/marin-community/marin/issues/764), [#1290](https://github.com/marin-community/marin/issues/1290)).  
   Include a short epsilon/schedule pilot before full matrix.

3. **SFT behavior depends on training recipe details** (see 8B retro and linked SFT issues).  
   Track retained base capability and avoid single-metric SFT conclusions.

4. **Data composition and shuffle implementation matter materially** (32B retro phase analyses).  
   Lock data mix and shuffle policy before architecture comparison.

## 8) Practical Prescriptions

1. Start from Marin's 150M/300M presets (`llama_150m` and `llama_300m`) to reduce config risk.
2. Add MoE using `custom_mixtral.py` knobs, not ad-hoc forked configs.
3. Keep resume semantics explicit in every run config (`initialize_from_checkpoint_path` + checkpoint cadence).
4. Add router telemetry as default logging in all MoE runs.
5. Freeze architecture and data settings before launching seed expansion.

## References

- [Marin repo](https://github.com/marin-community/marin)  
- [Marin issue #1183](https://github.com/marin-community/marin/issues/1183)  
- [Marin issue #1290](https://github.com/marin-community/marin/issues/1290)  
- [Marin issue #764](https://github.com/marin-community/marin/issues/764)  
- [Marin issue #935](https://github.com/marin-community/marin/issues/935)  
- [Marin issue #524](https://github.com/marin-community/marin/issues/524)  
- [Marin 8B retrospective](https://marin.community/reports/marin-8b-retrospective/)  
- [Marin 32B retrospective](https://marin.community/reports/marin-32b-retrospective/)
