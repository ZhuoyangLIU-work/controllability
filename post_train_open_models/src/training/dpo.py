"""DPO training pipeline for politeness preference pairs.

Uses standard TRL DPOTrainer for all models (no MoE subclass needed).
Routing diagnostics during DPO are not captured — TRL's DPO internals
don't reliably expose router_logits. DPO still logs aux_loss automatically
when output_router_logits=True.

Two adapter management paths:
- QLoRA (Qwen3): Adapter stacking — SFT adapter as base, DPO adapter on top
- bf16 (OLMoE/OLMo): Merge SFT adapter into base, apply fresh DPO LoRA
"""

import logging

import hydra
import wandb
from omegaconf import DictConfig
from peft import LoraConfig, PeftModel, get_peft_model
from trl import DPOConfig, DPOTrainer

from src.data.dpo_pairs import load_politeness_dpo_data
from src.models.loader import load_model_and_tokenizer_base
from src.models.lora_targets import resolve_lora_targets

logger = logging.getLogger(__name__)


@hydra.main(config_path="../../configs", config_name="config_dpo", version_base="1.3")
def train_dpo(cfg: DictConfig):
    wandb.init(
        project=cfg.wandb.project,
        name=cfg.run_name,
        group=cfg.wandb.group,
        tags=cfg.wandb.tags + ["dpo"],
        config=dict(cfg),
    )

    # Validate required config
    if not hasattr(cfg, "sft_adapter_path") or cfg.sft_adapter_path is None:
        raise ValueError(
            "cfg.sft_adapter_path is required for DPO training. "
            "Set it via CLI: sft_adapter_path=/path/to/sft/adapter"
        )

    # Load base model (no LoRA yet)
    model, tokenizer = load_model_and_tokenizer_base(cfg.model)

    precompute_ref = False
    model_adapter_name = None
    ref_adapter_name = None

    if cfg.model.quantization == "4bit":
        # QLoRA path: adapter stacking (cannot merge into quantized weights)
        model = PeftModel.from_pretrained(
            model, cfg.sft_adapter_path, adapter_name="sft"
        )
        dpo_lora_config = LoraConfig(
            r=cfg.model.lora.r,
            lora_alpha=cfg.model.lora.alpha,
            lora_dropout=cfg.model.lora.dropout,
            target_modules=resolve_lora_targets(cfg.lora.target, cfg.model.model_family),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model.add_adapter("dpo", dpo_lora_config)
        model.set_adapter("dpo")
        model_adapter_name = "dpo"
        ref_adapter_name = "sft"

        # For large MoE models, precompute ref logits to avoid double KV cache
        if cfg.get("precompute_ref_log_probs", False):
            precompute_ref = True
            ref_adapter_name = None
    else:
        # bf16 path: merge SFT adapter, then apply fresh DPO LoRA
        model = PeftModel.from_pretrained(model, cfg.sft_adapter_path)
        model = model.merge_and_unload()
        dpo_lora_config = LoraConfig(
            r=cfg.model.lora.r,
            lora_alpha=cfg.model.lora.alpha,
            lora_dropout=cfg.model.lora.dropout,
            target_modules=resolve_lora_targets(cfg.lora.target, cfg.model.model_family),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, dpo_lora_config)

    # Load DPO preference pairs
    train_ds, val_ds = load_politeness_dpo_data(cfg.task, seed=cfg.seed)

    # Enable router logits for aux_loss logging (TRL handles automatically)
    if cfg.model.is_moe:
        model.config.output_router_logits = True

    training_args = DPOConfig(
        output_dir=cfg.output_dir,
        beta=cfg.training.dpo_beta,
        learning_rate=cfg.training.lr,
        num_train_epochs=cfg.training.epochs,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=cfg.training.grad_accum,
        bf16=True,
        gradient_checkpointing=True,
        optim=cfg.training.optim,
        seed=cfg.seed,
        report_to="wandb",
        run_name=cfg.run_name,
        model_adapter_name=model_adapter_name,
        ref_adapter_name=ref_adapter_name,
        precompute_ref_log_probs=precompute_ref,
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    logger.info(f"Saved DPO adapter to {cfg.output_dir}")

    wandb.finish()


if __name__ == "__main__":
    train_dpo()
