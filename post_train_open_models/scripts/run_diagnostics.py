"""Post-hoc diagnostic analysis for MoE models.

Runs routing entropy, expert utilization, and loss landscape analysis
on trained checkpoints.
"""

import argparse
import json
import logging
import os

import torch
from peft import PeftModel
from torch.utils.data import DataLoader

from src.diagnostics.expert_utilization import compute_all_layer_utilization
from src.diagnostics.loss_landscape import compute_loss_landscape
from src.diagnostics.routing_entropy import compute_all_layer_entropy
from src.models.loader import _load_base_model, _load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_diagnostics(
    model_id: str,
    adapter_path: str,
    quantization: str,
    output_dir: str,
):
    """Run post-hoc diagnostics on a trained MoE model."""
    os.makedirs(output_dir, exist_ok=True)

    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"model_id": model_id, "quantization": quantization})
    model = _load_base_model(cfg)
    tokenizer = _load_tokenizer(model_id)

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        if quantization == "none":
            model = model.merge_and_unload()

    model.eval()
    model.config.output_router_logits = True

    # Run forward pass to get router logits
    dummy_texts = [
        "Please help me with this task.",
        "Write a polite response to a complaint.",
        "Can you review this document for me?",
    ]
    all_router_logits = []
    for text in dummy_texts:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        if outputs.router_logits:
            all_router_logits.append(outputs.router_logits)

    if all_router_logits:
        # Use the first batch's router logits for diagnostics
        router_logits = all_router_logits[0]

        # Routing entropy
        entropy_metrics = compute_all_layer_entropy(router_logits)
        with open(os.path.join(output_dir, "routing_entropy.json"), "w") as f:
            json.dump(entropy_metrics, f, indent=2)

        # Expert utilization
        top_k = model.config.num_experts_per_tok
        util_metrics = compute_all_layer_utilization(router_logits, top_k)
        with open(os.path.join(output_dir, "expert_utilization.json"), "w") as f:
            json.dump(util_metrics, f, indent=2)

    logger.info(f"Diagnostics saved to {output_dir}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--quantization", default="4bit")
    parser.add_argument("--output_dir", default="outputs/diagnostics/")
    args = parser.parse_args()

    run_diagnostics(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        quantization=args.quantization,
        output_dir=args.output_dir,
    )
