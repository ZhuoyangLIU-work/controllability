"""Contrastive Activation Addition (CAA) for both dense and MoE models.

Extracts steering vectors from contrastive (positive, negative) prompt pairs
and injects them during generation to steer model behavior along the
target dimension (e.g., politeness).

Reference: Rimsky et al. (2023), "Steering Llama 2 via Contrastive Activation Addition"
"""

import logging
from collections import defaultdict

import torch

from src.steering.hooks import ResidualStreamHooks

logger = logging.getLogger(__name__)


class CAASteeringEngine:
    """Contrastive Activation Addition for both dense and MoE models."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.hooks = ResidualStreamHooks(model)

    def extract_steering_vectors(
        self,
        contrastive_pairs: list[tuple[str, str]],
    ) -> dict[int, torch.Tensor]:
        """
        For each contrastive pair (positive, negative):
          1. Forward pass positive prompt, capture residual stream after each layer
          2. Forward pass negative prompt, capture residual stream after each layer
          3. Compute difference vector per layer
        Return: mean difference vector per layer.
        """
        layer_diffs = defaultdict(list)

        for pos_prompt, neg_prompt in contrastive_pairs:
            pos_inputs = self.tokenizer(
                pos_prompt, return_tensors="pt", padding=True, truncation=True
            ).to(self.model.device)
            neg_inputs = self.tokenizer(
                neg_prompt, return_tensors="pt", padding=True, truncation=True
            ).to(self.model.device)

            with self.hooks.capture_mode():
                pos_acts = self.hooks.capture(pos_inputs)
            with self.hooks.capture_mode():
                neg_acts = self.hooks.capture(neg_inputs)

            for layer_idx in pos_acts:
                # Mean pool over sequence dimension
                diff = pos_acts[layer_idx].mean(dim=1) - neg_acts[layer_idx].mean(dim=1)
                layer_diffs[layer_idx].append(diff)

        steering_vectors = {
            k: torch.stack(v).mean(dim=0)
            for k, v in layer_diffs.items()
        }

        logger.info(
            f"Extracted steering vectors from {len(contrastive_pairs)} pairs "
            f"across {len(steering_vectors)} layers"
        )
        return steering_vectors

    def generate_with_steering(
        self,
        prompt: str,
        steering_vectors: dict[int, torch.Tensor],
        alpha: float,
        target_layers: list[int] | None = None,
        **gen_kwargs,
    ) -> str:
        """Generate text with steering vector injected at specified layers."""
        layers = target_layers or list(steering_vectors.keys())
        scaled_vectors = {
            layer: alpha * steering_vectors[layer].to(self.model.device)
            for layer in layers
            if layer in steering_vectors
        }

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with self.hooks.injection_mode(scaled_vectors):
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def evaluate_steering_effect(
        self,
        prompts: list[str],
        steering_vectors: dict[int, torch.Tensor],
        alpha: float,
        target_layers: list[int] | None = None,
        **gen_kwargs,
    ) -> list[dict]:
        """Generate steered and unsteered responses for comparison."""
        results = []
        for prompt in prompts:
            # Unsteered baseline
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                baseline_out = self.model.generate(**inputs, **gen_kwargs)
            baseline_text = self.tokenizer.decode(baseline_out[0], skip_special_tokens=True)

            # Steered generation
            steered_text = self.generate_with_steering(
                prompt, steering_vectors, alpha, target_layers, **gen_kwargs
            )

            results.append({
                "prompt": prompt,
                "baseline": baseline_text,
                "steered": steered_text,
                "alpha": alpha,
            })

        return results

    def cleanup(self):
        """Remove hooks when done."""
        self.hooks.remove_hooks()
