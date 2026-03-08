"""Unified model and tokenizer loading for QLoRA (Qwen3) and bf16 (OLMoE/OLMo)."""

import logging

import torch
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.models.lora_targets import resolve_lora_targets
from src.models.router_config import configure_router

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(cfg: DictConfig):
    """
    Load model with LoRA applied + tokenizer.

    Args:
        cfg: Full Hydra config (needs cfg.model, cfg.lora, cfg.router).

    Handles two paths:
    - QLoRA (4bit): Qwen3 models with NF4 quantization
    - bf16: OLMoE/OLMo without quantization

    Configures MoE aux loss and router freezing for MoE models.
    """
    mcfg = cfg.model
    model = _load_base_model(mcfg)

    # Configure MoE aux loss before LoRA so model.config is clean
    if mcfg.is_moe:
        model.config.output_router_logits = True

    # Apply LoRA
    lora_config = LoraConfig(
        r=mcfg.lora.r,
        lora_alpha=mcfg.lora.alpha,
        lora_dropout=mcfg.lora.dropout,
        target_modules=resolve_lora_targets(cfg.lora.target, mcfg.model_family),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Configure router freezing (MoE only)
    if mcfg.is_moe:
        configure_router(model, cfg.router)

    model.gradient_checkpointing_enable()

    tokenizer = _load_tokenizer(mcfg.model_id)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Loaded {mcfg.model_id} | "
        f"quantization={mcfg.quantization} | "
        f"is_moe={mcfg.is_moe} | "
        f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)"
    )

    return model, tokenizer


def load_model_and_tokenizer_base(cfg: DictConfig):
    """Load base model without LoRA. Used by DPO which handles adapters separately."""
    model = _load_base_model(cfg)
    tokenizer = _load_tokenizer(cfg.model_id)
    return model, tokenizer


def _load_base_model(cfg: DictConfig):
    if cfg.quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    return model


def _load_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
