"""
Pretraining matrix for dense vs MoE on 4xA40.

This script operationalizes the matrix from:
gpt_new_docs/03_experiment_design_4xa40_1e20.md
"""

from __future__ import annotations

if __package__ in {None, ""}:
    import pathlib
    import sys

    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import dataclass
import math
import os

from fray.cluster import ResourceConfig
from levanter.data.text import TextLmDatasetFormat

from experiments.defaults import default_tokenize, default_train
from experiments.evals.evals import default_eval
from experiments.evals.task_configs import CORE_TASKS, MMLU_0_SHOT, MMLU_5_SHOT
from experiments.marin_models import marin_tokenizer
from experiments.simple_train_config import SimpleTrainConfig
from marin.execution.executor import ExecutorStep, executor_main

from marin_experiments.common import (
    A40_X4,
    GLOBAL_TRAIN_BATCH,
    SEQ_LEN,
    dense_150m_cfg,
    dense_300m_cfg,
    get_pretokenized_dataset,
    moe_150m_cfg,
    moe_300m_cfg,
    tokens_to_steps,
)

# Token budgets from the 03 design doc.
TARGET_TOKENS_150M = 6_000_000_000
TARGET_TOKENS_300M = 4_000_000_000

SEEDS = (1, 2)
MODEL_NAMES = ("dense_150m", "moe_150m", "dense_300m", "moe_300m")
IN_TRAIN_EVAL_TASKS = (*CORE_TASKS, MMLU_0_SHOT)
FINAL_EVAL_TASKS = (*IN_TRAIN_EVAL_TASKS, MMLU_5_SHOT)
LOCAL_SMOKE_DATASET = "roneneldan/TinyStories"


@dataclass(frozen=True)
class PretrainSpec:
    name: str
    model_cfg: object
    target_tokens: int
    peak_lr: float
    tags: tuple[str, ...]


def _env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw)


def _resolve_resource_config() -> ResourceConfig:
    preset = (os.environ.get("PRETRAIN_RESOURCE") or os.environ.get("PRETRAIN_RESOURCES") or "a40_x4").lower()
    if preset in {"a40_x4", "a40", "gpu"}:
        return A40_X4
    if preset in {"cpu", "local_cpu"}:
        cpu = _env_int("PRETRAIN_CPU_COUNT") or max(1, (os.cpu_count() or 1) // 2)
        ram = os.environ.get("PRETRAIN_CPU_RAM", "24g")
        return ResourceConfig.with_cpu(cpu=cpu, ram=ram, preemptible=False)
    raise ValueError(
        f"Unknown PRETRAIN_RESOURCE/PRETRAIN_RESOURCES value: {preset!r}. "
        "Valid options: a40_x4, cpu."
    )


def _resolve_tokenized_dataset():
    if _env_flag("PRETRAIN_USE_TINYSTORIES_TOKENIZE", default=False):
        sample_count = _env_int("PRETRAIN_TINYSTORIES_SAMPLE_COUNT") or 512
        if sample_count <= 0:
            raise ValueError("PRETRAIN_TINYSTORIES_SAMPLE_COUNT must be a positive integer.")
        return default_tokenize(
            name="pretrain_smoke_tinystories",
            dataset=LOCAL_SMOKE_DATASET,
            tokenizer=marin_tokenizer,
            format=TextLmDatasetFormat(),
            sample_count=sample_count,
        )
    return get_pretokenized_dataset()


def _resolve_selected_models() -> tuple[str, ...]:
    raw = os.environ.get("PRETRAIN_MODELS")
    if not raw:
        return MODEL_NAMES
    models = tuple(s.strip() for s in raw.split(",") if s.strip())
    invalid = [m for m in models if m not in MODEL_NAMES]
    if invalid:
        raise ValueError(f"Unknown PRETRAIN_MODELS entries: {invalid}. Valid options: {MODEL_NAMES}")
    return models


def _resolve_selected_seeds() -> tuple[int, ...]:
    raw = os.environ.get("PRETRAIN_SEEDS")
    if not raw:
        return SEEDS
    seeds = tuple(int(s.strip()) for s in raw.split(",") if s.strip())
    if not seeds:
        raise ValueError("PRETRAIN_SEEDS is set but empty after parsing.")
    return seeds


def _build_train_config(*, resources: ResourceConfig, target_tokens: int, peak_lr: float, seed: int) -> SimpleTrainConfig:
    num_train_steps = _env_int("PRETRAIN_OVERRIDE_STEPS") or tokens_to_steps(target_tokens)
    train_batch_size = _env_int("PRETRAIN_OVERRIDE_BATCH") or GLOBAL_TRAIN_BATCH
    train_seq_len = _env_int("PRETRAIN_OVERRIDE_SEQ_LEN") or SEQ_LEN
    steps_per_export = _env_int("PRETRAIN_OVERRIDE_STEPS_PER_EXPORT") or 500
    steps_per_hf_export = _env_int("PRETRAIN_OVERRIDE_STEPS_PER_HF_EXPORT") or max(1, steps_per_export)
    per_device_parallelism = _env_int("PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM")
    per_device_eval_parallelism = _env_int("PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM")

    if num_train_steps <= 0:
        raise ValueError("PRETRAIN_OVERRIDE_STEPS must be a positive integer.")
    if train_batch_size <= 0:
        raise ValueError("PRETRAIN_OVERRIDE_BATCH must be a positive integer.")
    if train_seq_len <= 0 or train_seq_len > SEQ_LEN:
        raise ValueError(f"PRETRAIN_OVERRIDE_SEQ_LEN must be in [1, {SEQ_LEN}].")
    if steps_per_export <= 0:
        raise ValueError("PRETRAIN_OVERRIDE_STEPS_PER_EXPORT must be a positive integer.")
    if steps_per_hf_export <= 0:
        raise ValueError("PRETRAIN_OVERRIDE_STEPS_PER_HF_EXPORT must be a positive integer.")
    if per_device_parallelism is not None and per_device_parallelism <= 0:
        raise ValueError("PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM must be a positive integer when set.")
    if per_device_eval_parallelism is not None and per_device_eval_parallelism <= 0:
        raise ValueError("PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM must be a positive integer when set.")
    if per_device_parallelism is not None and per_device_parallelism > train_batch_size:
        raise ValueError("PRETRAIN_OVERRIDE_PER_DEVICE_PARALLELISM cannot exceed PRETRAIN_OVERRIDE_BATCH.")
    if per_device_eval_parallelism is not None and per_device_eval_parallelism > train_batch_size:
        raise ValueError("PRETRAIN_OVERRIDE_PER_DEVICE_EVAL_PARALLELISM cannot exceed PRETRAIN_OVERRIDE_BATCH.")

    if per_device_eval_parallelism is None and per_device_parallelism is not None:
        per_device_eval_parallelism = per_device_parallelism

    # Run harness at ~25/50/75% of training; Levanter also forces a final eval at end.
    steps_per_task_eval = max(1, math.ceil(num_train_steps / 4))
    return SimpleTrainConfig(
        resources=resources,
        train_batch_size=train_batch_size,
        train_seq_len=train_seq_len,
        num_train_steps=num_train_steps,
        learning_rate=peak_lr,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        epsilon=1e-8,
        max_grad_norm=1.0,
        # WSDS-style approximation: warmup + long plateau + decay tail.
        warmup=0.01,
        decay=0.20,
        lr_schedule="linear",
        min_lr_ratio=0.1,
        steps_per_eval=500,
        steps_per_task_eval=steps_per_task_eval,
        steps_per_export=steps_per_export,
        # Final eval discovers the latest HF checkpoint from the train step output.
        steps_per_hf_export=steps_per_hf_export,
        # Gradient accumulation control: lower per-device value reduces memory while
        # preserving global batch via accumulation.
        per_device_parallelism=per_device_parallelism if per_device_parallelism is not None else -1,
        per_device_eval_parallelism=per_device_eval_parallelism,
        data_seed=seed,
    )


def build_steps() -> list[ExecutorStep]:
    tokenized = _resolve_tokenized_dataset()
    resources = _resolve_resource_config()
    enable_in_train_harness = _env_flag("PRETRAIN_ENABLE_IN_TRAIN_HARNESS", default=True)
    enable_final_eval = _env_flag("PRETRAIN_ENABLE_FINAL_EVAL", default=True)
    use_default_validation = _env_flag("PRETRAIN_USE_DEFAULT_VALIDATION", default=True)
    in_train_eval_tasks = IN_TRAIN_EVAL_TASKS if enable_in_train_harness else ()

    selected_models = set(_resolve_selected_models())
    selected_seeds = _resolve_selected_seeds()
    specs = (
        PretrainSpec(
            name="dense_150m",
            model_cfg=dense_150m_cfg(),
            target_tokens=TARGET_TOKENS_150M,
            peak_lr=3e-4,
            tags=("arch:dense", "scale:150m"),
        ),
        PretrainSpec(
            name="moe_150m",
            model_cfg=moe_150m_cfg(lbl_coef=0.01, rzl_coef=0.0),
            target_tokens=TARGET_TOKENS_150M,
            peak_lr=3e-4,
            tags=("arch:moe", "scale:150m"),
        ),
        PretrainSpec(
            name="dense_300m",
            model_cfg=dense_300m_cfg(),
            target_tokens=TARGET_TOKENS_300M,
            peak_lr=2.5e-4,
            tags=("arch:dense", "scale:300m"),
        ),
        PretrainSpec(
            name="moe_300m",
            model_cfg=moe_300m_cfg(lbl_coef=0.01, rzl_coef=0.0),
            target_tokens=TARGET_TOKENS_300M,
            peak_lr=2.5e-4,
            tags=("arch:moe", "scale:300m"),
        ),
    )

    selected_runs: list[tuple[PretrainSpec, int]] = []
    for spec in specs:
        if spec.name not in selected_models:
            continue
        for seed in selected_seeds:
            selected_runs.append((spec, seed))

    max_runs_raw = os.environ.get("PRETRAIN_MAX_RUNS")
    if max_runs_raw:
        max_runs = int(max_runs_raw)
        if max_runs <= 0:
            raise ValueError("PRETRAIN_MAX_RUNS must be a positive integer.")
        selected_runs = selected_runs[:max_runs]

    steps: list[ExecutorStep] = []
    for spec, seed in selected_runs:
        run_name = f"polite_arch_pretrain/{spec.name}_s{seed}"
        train_cfg = _build_train_config(
            resources=resources,
            target_tokens=spec.target_tokens,
            peak_lr=spec.peak_lr,
            seed=seed,
        )
        train_step = default_train(
            name=run_name,
            tokenized=tokenized,
            model_config=spec.model_cfg,
            train_config=train_cfg,
            tags=[*spec.tags, f"seed:{seed}", "project:politeness_steerability"],
            use_default_validation=use_default_validation,
            eval_harness_tasks=in_train_eval_tasks,
        )
        steps.append(train_step)
        if enable_final_eval:
            final_eval_step = default_eval(
                step=train_step,
                resource_config=resources,
                evals=list(FINAL_EVAL_TASKS),
                discover_latest_checkpoint=True,
            )
            steps.append(final_eval_step)

    if not steps:
        raise RuntimeError("No pretraining steps selected. Check PRETRAIN_MODELS/PRETRAIN_SEEDS/PRETRAIN_MAX_RUNS.")

    return steps


if __name__ == "__main__":
    executor_main(
        steps=build_steps(),
        description=(
            "Dense vs MoE pretraining matrix on 4xA40 for politeness "
            "fine-tunability and steerability study"
        ),
    )
