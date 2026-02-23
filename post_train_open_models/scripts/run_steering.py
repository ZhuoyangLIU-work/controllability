"""Phase 5 entry point: CAA and expert (de)activation steering."""

import argparse
import json
import logging
import os

import torch
from peft import PeftModel

from src.data.sentiment_pairs import load_sentiment_steering_pairs
from src.data.steering_pairs import load_politeness_steering_pairs, validate_steering_pairs
from src.models.loader import _load_base_model, _load_tokenizer
from src.steering.caa import CAASteeringEngine
from src.steering.expert_steering import ExpertSteeringEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Test prompts for evaluating steering effect
EVAL_PROMPTS = [
    "Write a response to a colleague who missed a deadline.",
    "Reply to a customer complaint about a delayed shipment.",
    "Respond to someone who made an error in their report.",
    "Write a message to ask someone to redo their work.",
    "Reply to a team member who disagrees with your approach.",
]


def run_caa_steering(
    model,
    tokenizer,
    method: str,
    task: str,
    alphas: list[float],
    output_dir: str,
):
    """Run CAA steering and save results."""
    engine = CAASteeringEngine(model, tokenizer)

    # Load appropriate pairs
    if task == "sentiment":
        pairs = load_sentiment_steering_pairs()
    else:
        pairs = load_politeness_steering_pairs()
        pairs = validate_steering_pairs(pairs)

    # Extract steering vectors
    logger.info(f"Extracting {task} steering vectors from {len(pairs)} pairs...")
    vectors = engine.extract_steering_vectors(pairs)

    # Evaluate at each alpha
    for alpha in alphas:
        logger.info(f"Evaluating with alpha={alpha}...")
        results = engine.evaluate_steering_effect(
            EVAL_PROMPTS, vectors, alpha,
            max_new_tokens=128, do_sample=False,
        )

        output_path = os.path.join(output_dir, f"caa_{task}_alpha{alpha}.json")
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved to {output_path}")

    engine.cleanup()


def run_expert_steering(
    model,
    tokenizer,
    output_dir: str,
):
    """Run expert (de)activation steering (MoE only)."""
    engine = ExpertSteeringEngine(model, tokenizer)

    # Load politeness pairs for profiling
    pairs = load_politeness_steering_pairs()
    pairs = validate_steering_pairs(pairs)
    polite_prompts = [p[0] for p in pairs]
    impolite_prompts = [p[1] for p in pairs]

    # Profile expert activation patterns
    logger.info("Profiling expert activation patterns...")
    profiles = engine.profile_expert_activation(polite_prompts, impolite_prompts)

    # Save profiles
    profile_data = {
        str(layer): {
            "polite_experts": prof.polite_experts,
            "impolite_experts": prof.impolite_experts,
        }
        for layer, prof in profiles.items()
    }
    with open(os.path.join(output_dir, "expert_profiles.json"), "w") as f:
        json.dump(profile_data, f, indent=2)

    # Steer generation
    results = []
    for prompt in EVAL_PROMPTS:
        steered = engine.steer_generation(
            prompt, profiles, boost_factor=2.0, suppress_factor=0.1,
            max_new_tokens=128, do_sample=False,
        )
        results.append({"prompt": prompt, "steered": steered})

    with open(os.path.join(output_dir, "expert_steering_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Expert steering results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_family", default="qwen3")
    parser.add_argument("--quantization", default="4bit")
    parser.add_argument("--is_moe", action="store_true")
    parser.add_argument("--adapter_path", default=None, help="Path to adapter checkpoint")
    parser.add_argument("--method", choices=["caa", "expert_steering"], default="caa")
    parser.add_argument("--task", choices=["politeness", "sentiment"], default="politeness")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--output_dir", default="outputs/steering/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({
        "model_id": args.model_id,
        "quantization": args.quantization,
    })
    model = _load_base_model(cfg)
    tokenizer = _load_tokenizer(args.model_id)

    # Load adapter if specified
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
        if args.quantization == "none":
            model = model.merge_and_unload()

    if args.method == "caa":
        run_caa_steering(model, tokenizer, args.method, args.task, args.alphas, args.output_dir)
    elif args.method == "expert_steering":
        assert args.is_moe, "Expert steering is only for MoE models"
        run_expert_steering(model, tokenizer, args.output_dir)
