"""SFT training pipeline via TRL SFTTrainer (MoESFTTrainer for MoE models)."""

import logging
import math

import hydra
import wandb
from omegaconf import DictConfig
from trl import SFTConfig, SFTTrainer

from src.data.politeness import load_politeness_sft_data
from src.data.recommendation import load_recommendation_sft_data
from src.models.loader import load_model_and_tokenizer
from src.models.router_config import get_num_experts
from src.training.callbacks import (
    MoESFTTrainer,
    RoutingDiagnosticsCallback,
    RouterStagingCallback,
)

logger = logging.getLogger(__name__)


def estimate_total_steps(cfg: DictConfig, train_ds) -> int:
    """Estimate total training steps for staged router callback."""
    effective_batch = cfg.training.batch_size * cfg.training.grad_accum
    steps_per_epoch = math.ceil(len(train_ds) / effective_batch)
    return steps_per_epoch * cfg.training.epochs


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def train_sft(cfg: DictConfig):
    # Initialize W&B
    wandb.init(
        project=cfg.wandb.project,
        name=cfg.run_name,
        group=cfg.wandb.group,
        tags=list(cfg.wandb.tags) + ["sft"],
        config=dict(cfg),
    )

    # Load model + tokenizer
    model, tokenizer = load_model_and_tokenizer(cfg)

    # Load task data
    if cfg.task.name == "politeness":
        train_ds, val_ds = load_politeness_sft_data(cfg.task, seed=cfg.seed)
    elif cfg.task.name == "recommendation":
        train_ds, val_ds = load_recommendation_sft_data(cfg.task, seed=cfg.seed)
    else:
        raise ValueError(f"Unknown task: {cfg.task.name}")

    # Configure auxiliary load-balancing loss coefficient
    if cfg.model.is_moe:
        model.config.router_aux_loss_coef = cfg.training.get("aux_loss_coef", 0.0)

    # Build callbacks
    callbacks = []
    routing_callback = None
    if cfg.model.is_moe:
        routing_callback = RoutingDiagnosticsCallback(
            num_experts=get_num_experts(model),
            top_k=model.config.num_experts_per_tok,
        )
        callbacks.append(routing_callback)
        if cfg.router.strategy == "staged":
            total_steps = estimate_total_steps(cfg, train_ds)
            callbacks.append(RouterStagingCallback(model, total_steps))

    # Determine greater_is_better from metric name
    primary_metric = cfg.task.primary_metric
    greater_is_better = "loss" not in primary_metric

    # Configure trainer
    training_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.training.epochs,
        learning_rate=cfg.training.lr,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=cfg.training.grad_accum,
        max_length=cfg.task.max_seq_len,
        bf16=True,
        gradient_checkpointing=True,
        optim=cfg.training.optim,
        logging_steps=cfg.training.logging_steps,
        save_strategy=cfg.training.save_strategy,
        eval_strategy=cfg.training.eval_strategy,
        load_best_model_at_end=cfg.training.load_best_model_at_end,
        metric_for_best_model=primary_metric,
        greater_is_better=greater_is_better,
        seed=cfg.seed,
        report_to="wandb",
        run_name=cfg.run_name,
    )

    # Use MoE trainer subclass for MoE models, standard SFTTrainer for dense
    if cfg.model.is_moe:
        trainer = MoESFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            callbacks=callbacks,
            routing_callback=routing_callback,
        )
    else:
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            callbacks=callbacks,
        )

    trainer.train()

    # Save adapter only
    trainer.save_model(cfg.output_dir)
    logger.info(f"Saved adapter to {cfg.output_dir}")

    # Save W&B run ID so eval can resume this run to sync metrics
    import os
    with open(os.path.join(cfg.output_dir, "wandb_run_id.txt"), "w") as f:
        f.write(wandb.run.id)

    wandb.finish()


if __name__ == "__main__":
    train_sft()
