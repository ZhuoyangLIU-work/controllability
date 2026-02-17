"""
Politeness SFT matrix (full SFT mode) for pretrained checkpoints.

This uses Marin's default_sft path and is designed to be filled with checkpoint
paths after pretraining runs finish.
"""

from __future__ import annotations

import os

if __package__ in {None, ""}:
    import pathlib
    import sys

    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from levanter.data.text import TextLmDatasetFormat

from experiments.defaults import default_sft, default_tokenize
from experiments.simple_sft_config import SimpleSFTConfig
from marin.execution.executor import ExecutorStep, executor_main

from marin_experiments.common import (
    A40_X4,
    SEQ_LEN,
    dense_150m_cfg,
    dense_300m_cfg,
    marin_tokenizer,
    tokenized_cache_as_mixture,
)

# Fill these after pretraining produces checkpoints.
# Example:
# CHECKPOINTS = {
#   "dense_150m_s1": "gs://.../checkpoints/step-11445",
#   "dense_300m_s1": "gs://.../checkpoints/step-7630",
# }
CHECKPOINTS: dict[str, str] = {}


def _resolve_politeness_data() -> tuple[list[ExecutorStep], object]:
    """
    Resolve tokenized politeness data source.

    Priority:
    1) POLITENESS_TOKENIZED_DATA (already tokenized path/InputName string)
    2) POLITENESS_RAW_DATA_GLOB (raw files glob; we tokenize with marin_tokenizer)
    """
    tokenized = os.environ.get("POLITENESS_TOKENIZED_DATA")
    if tokenized:
        name = os.environ.get("POLITENESS_TOKENIZED_DATA_NAME", "politeness_tokenized_cache")
        return [], tokenized_cache_as_mixture(tokenized, dataset_name=name)

    raw_glob = os.environ.get("POLITENESS_RAW_DATA_GLOB")
    if not raw_glob:
        raise RuntimeError(
            "Set POLITENESS_TOKENIZED_DATA or POLITENESS_RAW_DATA_GLOB before running SFT matrix."
        )

    tokenize_step = default_tokenize(
        name="politeness/sft_raw_tokenized",
        dataset=raw_glob,
        tokenizer=marin_tokenizer,
        format=TextLmDatasetFormat(),
    )
    return [tokenize_step], tokenize_step


def _model_config_for_key(key: str):
    if key.startswith("dense_150m"):
        return dense_150m_cfg()
    if key.startswith("dense_300m"):
        return dense_300m_cfg()
    raise ValueError(
        f"Unsupported checkpoint key '{key}'. "
        "Only dense_150m* and dense_300m* are supported by this SFT config."
    )


def build_steps() -> list[ExecutorStep]:
    if not CHECKPOINTS:
        raise RuntimeError(
            "CHECKPOINTS is empty. Populate marin_experiments/exp_politeness_sft_matrix.py::CHECKPOINTS first."
        )

    prep_steps, tokenized_data = _resolve_politeness_data()

    steps = [*prep_steps]
    for key, checkpoint in CHECKPOINTS.items():
        sft_cfg = SimpleSFTConfig(
            resources=A40_X4,
            train_batch_size=32,
            num_train_steps=3000,
            learning_rate=2e-5,
            weight_decay=0.01,
            warmup=0.05,
            decay=0.2,
            lr_schedule="linear",
            min_lr_ratio=0.1,
            max_seq_len=SEQ_LEN,
            initialize_from_checkpoint_path=checkpoint,
            steps_per_eval=250,
            steps_per_checkpoint=250,
            steps_per_hf_export=-1,
            z_loss_weight=0.0,
            seed=1,
            per_device_parallelism=1,
        )

        step = default_sft(
            name=f"polite_arch_sft/{key}",
            tokenized=tokenized_data,
            model_config=_model_config_for_key(key),
            sft_config=sft_cfg,
            tags=("project:politeness_steerability", "task:politeness", "mode:full_sft"),
        )
        steps.append(step)

    return steps


if __name__ == "__main__":
    executor_main(
        steps=build_steps(),
        description="Politeness full-SFT matrix for dense pretrained checkpoints",
    )
