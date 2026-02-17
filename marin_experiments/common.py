"""Shared config helpers for 4xA40 Marin experiments."""

from __future__ import annotations

import math
import os
from dataclasses import replace

from fray.cluster import ResourceConfig
from levanter.data.text import DatasetComponent, LMMixtureDatasetConfig, TextLmDatasetFormat, UrlDatasetSourceConfig
from marin.execution.executor import ExecutorStep, InputName

from experiments.llama import llama_150m, llama_300m
from experiments.marin_models import marin_tokenizer
from experiments.speedrun.custom_mixtral import MixtralConfig

SEQ_LEN = 4096
GLOBAL_TRAIN_BATCH = 128
TOKENS_PER_STEP = SEQ_LEN * GLOBAL_TRAIN_BATCH

# Resource preset from the design doc.
A40_X4 = ResourceConfig.with_gpu("A40-48G", count=4)

# MoE matching constants: we match active FFN width to dense FFN width via
# top_k * expert_intermediate_dim == dense_intermediate_dim.
MOE_NUM_EXPERTS = 8
MOE_TOP_K = 2
DENSE_150M_D_FF = 1792
DENSE_300M_D_FF = 2688

if DENSE_150M_D_FF % MOE_TOP_K != 0:
    raise ValueError(f"DENSE_150M_D_FF ({DENSE_150M_D_FF}) must be divisible by MOE_TOP_K ({MOE_TOP_K}).")
if DENSE_300M_D_FF % MOE_TOP_K != 0:
    raise ValueError(f"DENSE_300M_D_FF ({DENSE_300M_D_FF}) must be divisible by MOE_TOP_K ({MOE_TOP_K}).")

MOE_150M_EXPERT_D_FF = DENSE_150M_D_FF // MOE_TOP_K
MOE_300M_EXPERT_D_FF = DENSE_300M_D_FF // MOE_TOP_K


TokenizedInput = InputName | ExecutorStep | LMMixtureDatasetConfig


def tokens_to_steps(total_tokens: int, *, tokens_per_step: int = TOKENS_PER_STEP) -> int:
    """Convert target token budget into a step count."""
    return int(math.ceil(total_tokens / tokens_per_step))


def tokenized_cache_as_mixture(cache_path: str, *, dataset_name: str | None = None) -> LMMixtureDatasetConfig:
    """
    Build a tokenized-data config that points at an existing Levanter cache path.

    This is used for env-var overrides where users provide an already-tokenized
    dataset cache instead of a Marin tokenization step.
    """
    normalized = cache_path.rstrip("/")
    component_name = dataset_name or os.path.basename(normalized) or "tokenized_cache"

    fmt = TextLmDatasetFormat()
    source = UrlDatasetSourceConfig(
        tags=["source:override_pretokenized_cache"],
        cache_dir=normalized,
        format=fmt,
        train_urls=[],
        validation_urls=[],
    )
    component = DatasetComponent(
        source=source,
        cache_dir=normalized,
        format=fmt,
        tags=["source:override_pretokenized_cache"],
    )
    return LMMixtureDatasetConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        shuffle=True,
        permutation_type="feistel",
        components={component_name: component},
        train_weights={component_name: 1.0},
    )


def get_pretokenized_dataset() -> TokenizedInput:
    """
    Resolve pretokenized dataset input for training.

    Priority:
    1) MARIN_TOKENIZED_DATA env var (path to pretokenized cache)
    2) Marin prebuilt FineWeb-EDU 10B subcache
    """
    override = os.environ.get("MARIN_TOKENIZED_DATA")
    if override:
        name = os.environ.get("MARIN_TOKENIZED_DATA_NAME")
        return tokenized_cache_as_mixture(override, dataset_name=name)

    # Lazy import to avoid network lookups during module import when using an override.
    from experiments.speedrun.prebuilt_caches import fineweb_edu_subcache_10B

    return fineweb_edu_subcache_10B


def dense_150m_cfg():
    """Dense 150M preset using Marin's llama_150m geometry at seq_len 4096."""
    return replace(llama_150m, max_seq_len=SEQ_LEN)


def dense_300m_cfg():
    """Dense 300M template promoted to seq_len 4096."""
    return replace(llama_300m, max_seq_len=SEQ_LEN)


def moe_150m_cfg(*, lbl_coef: float | None = 0.01, rzl_coef: float | None = 0.0) -> MixtralConfig:
    """MoE config where active FFN width (top_k * expert_d_ff) matches dense-150M."""
    return MixtralConfig(
        seq_len=SEQ_LEN,
        hidden_dim=512,
        intermediate_dim=MOE_150M_EXPERT_D_FF,
        num_layers=6,
        num_heads=8,
        num_kv_heads=8,
        n_routed_experts=MOE_NUM_EXPERTS,
        num_experts_per_tok=MOE_TOP_K,
        lbl_coef=lbl_coef,
        rzl_coef=rzl_coef,
        gradient_checkpointing=True,
        scan_layers=True,
        use_gmm=False,
    )


def moe_300m_cfg(*, lbl_coef: float | None = 0.01, rzl_coef: float | None = 0.0) -> MixtralConfig:
    """MoE config where active FFN width (top_k * expert_d_ff) matches dense-300M."""
    return MixtralConfig(
        seq_len=SEQ_LEN,
        hidden_dim=768,
        intermediate_dim=MOE_300M_EXPERT_D_FF,
        num_layers=12,
        num_heads=12,
        num_kv_heads=12,
        n_routed_experts=MOE_NUM_EXPERTS,
        num_experts_per_tok=MOE_TOP_K,
        lbl_coef=lbl_coef,
        rzl_coef=rzl_coef,
        gradient_checkpointing=True,
        scan_layers=True,
        use_gmm=False,
    )

