"""Evaluation entry point for task-specific and alignment tax evaluation."""

import argparse
import json
import logging
import os

import torch
import wandb
from peft import PeftModel

from src.evaluation.alignment_tax import run_alignment_tax_eval
from src.evaluation.politeness_eval import PolitenessEvaluator
from src.evaluation.recommendation_eval import evaluate_binary_accuracy
from src.models.loader import _load_base_model, _load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_task_eval(
    model_id: str,
    adapter_path: str,
    quantization: str,
    eval_type: str,
    output_dir: str,
    wandb_run_id: str | None = None,
):
    """Run evaluation on a checkpoint."""
    os.makedirs(output_dir, exist_ok=True)

    if eval_type == "alignment_tax":
        results = run_alignment_tax_eval(
            adapter_path=adapter_path,
            base_model_id=model_id,
            output_dir=output_dir,
            quantization=quantization,
        )
    else:
        # Load model for task-specific eval
        from omegaconf import OmegaConf
        cfg = OmegaConf.create({"model_id": model_id, "quantization": quantization})
        model = _load_base_model(cfg)
        tokenizer = _load_tokenizer(model_id)

        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path)
            if quantization == "none":
                model = model.merge_and_unload()

        model.eval()

        if eval_type == "politeness":
            evaluator = PolitenessEvaluator()
            eval_prompts = [
                "Write a response to a colleague who missed a deadline.",
                "Reply to a customer complaint about a delayed shipment.",
                "Respond to someone who made an error in their report.",
            ]
            results = evaluator.evaluate_model_outputs(
                model, tokenizer, eval_prompts
            )
        elif eval_type == "recommendation":
            from datasets import load_from_disk
            eval_ds = load_from_disk(os.path.join("data", "recommendation_test"))
            results = evaluate_binary_accuracy(model, tokenizer, eval_ds)
        else:
            raise ValueError(f"Unknown eval_type: {eval_type}")

        del model
        torch.cuda.empty_cache()

    # Save results
    output_path = os.path.join(output_dir, f"eval_{eval_type}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Evaluation results saved to {output_path}")

    # Sync results to W&B training run if run ID provided
    if wandb_run_id:
        with wandb.init(
            id=wandb_run_id, resume="must", project="moe-vs-dense-posttrain"
        ):
            wandb.summary.update(results)
        logger.info(f"Synced eval results to W&B run {wandb_run_id}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--quantization", default="4bit")
    parser.add_argument("--eval_type", choices=["politeness", "recommendation", "alignment_tax"],
                        required=True)
    parser.add_argument("--output_dir", default="outputs/eval/")
    parser.add_argument("--wandb_run_id", default=None,
                        help="W&B run ID to sync eval results to (resumes the training run)")
    args = parser.parse_args()

    run_task_eval(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        quantization=args.quantization,
        eval_type=args.eval_type,
        output_dir=args.output_dir,
        wandb_run_id=args.wandb_run_id,
    )
