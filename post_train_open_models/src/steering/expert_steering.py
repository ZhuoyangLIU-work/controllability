"""Expert (De)Activation steering — MoE-specific behavioral steering.

Profiles which experts activate differentially on polite vs impolite inputs,
then boosts/suppresses specific experts at inference by modifying gating logits
before top-K selection.

This is an MoE-unique capability — dense models have no equivalent.
"""

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass
class ExpertProfile:
    """Per-layer expert activation differential profile."""
    polite_experts: list[int]      # Top-K polite-linked expert indices
    impolite_experts: list[int]    # Top-K impolite-linked expert indices
    diff_scores: torch.Tensor      # Per-expert activation difference (polite - impolite)


class ExpertSteeringEngine:
    """
    MoE-specific steering via expert (de)activation.
    Profiles which experts activate differentially on polite vs impolite inputs,
    then boosts/suppresses specific experts at inference.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def profile_expert_activation(
        self,
        polite_prompts: list[str],
        impolite_prompts: list[str],
        top_k_experts: int = 5,
    ) -> dict[int, ExpertProfile]:
        """
        For each MoE layer, compute per-expert average activation frequency
        on polite vs impolite prompts. Return top-K differentially activated
        experts per layer.
        """
        polite_usage = self._compute_expert_usage(polite_prompts)
        impolite_usage = self._compute_expert_usage(impolite_prompts)

        profiles = {}
        for layer_idx in polite_usage:
            diff = polite_usage[layer_idx] - impolite_usage[layer_idx]
            top_polite = diff.topk(top_k_experts).indices.tolist()
            top_impolite = (-diff).topk(top_k_experts).indices.tolist()
            profiles[layer_idx] = ExpertProfile(
                polite_experts=top_polite,
                impolite_experts=top_impolite,
                diff_scores=diff,
            )

        logger.info(f"Profiled expert activation across {len(profiles)} MoE layers")
        return profiles

    def _compute_expert_usage(self, prompts: list[str]) -> dict[int, torch.Tensor]:
        """Compute per-layer expert usage frequency across prompts."""
        self.model.config.output_router_logits = True
        layer_counts = {}

        for prompt in prompts:
            inputs = self.tokenizer(
                prompt, return_tensors="pt", padding=True, truncation=True
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            if not hasattr(outputs, "router_logits") or outputs.router_logits is None:
                raise ValueError(
                    "Model did not return router_logits. "
                    "Ensure model.config.output_router_logits = True."
                )

            for layer_idx, logits in enumerate(outputs.router_logits):
                # logits: (batch * seq_len, num_experts)
                num_experts = logits.shape[-1]
                probs = torch.softmax(logits.float(), dim=-1)
                top_k = self.model.config.num_experts_per_tok
                _, selected = torch.topk(probs, top_k, dim=-1)

                counts = torch.zeros(num_experts, device=logits.device)
                for k in range(top_k):
                    counts.scatter_add_(
                        0, selected[:, k],
                        torch.ones_like(selected[:, k], dtype=torch.float),
                    )

                if layer_idx not in layer_counts:
                    layer_counts[layer_idx] = torch.zeros(num_experts, device=logits.device)
                layer_counts[layer_idx] += counts

        # Normalize to frequencies
        for layer_idx in layer_counts:
            total = layer_counts[layer_idx].sum()
            if total > 0:
                layer_counts[layer_idx] /= total

        return layer_counts

    def steer_generation(
        self,
        prompt: str,
        profiles: dict[int, ExpertProfile],
        boost_factor: float = 2.0,
        suppress_factor: float = 0.1,
        **gen_kwargs,
    ) -> str:
        """
        At inference, modify gating logits before top-K selection:
        - Boost polite-linked experts by adding to their gate logits
        - Suppress impolite-linked experts by subtracting from their gate logits
        Uses temporary hooks, cleaned up after generation.
        """
        hooks = []
        layers = self._get_moe_layers()

        for layer_idx, profile in profiles.items():
            if layer_idx >= len(layers):
                continue
            gate_module = self._get_gate_module(layers[layer_idx])
            hook = gate_module.register_forward_hook(
                self._make_gate_hook(profile, boost_factor, suppress_factor)
            )
            hooks.append(hook)

        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        finally:
            for h in hooks:
                h.remove()

    def _make_gate_hook(self, profile: ExpertProfile, boost: float, suppress: float):
        """Create a forward hook that modifies gate logits."""
        def hook_fn(module, input, output):
            # output is the gate logits: (batch * seq_len, num_experts)
            logits = output.clone()
            for expert_idx in profile.polite_experts:
                logits[:, expert_idx] += boost
            for expert_idx in profile.impolite_experts:
                logits[:, expert_idx] -= suppress
            return logits
        return hook_fn

    def _get_moe_layers(self):
        """Get decoder layers from the model, unwrapping PEFT if needed."""
        model = self.model
        while hasattr(model, "base_model"):
            model = model.base_model
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        raise ValueError(f"Cannot find decoder layers in {type(self.model)}")

    def _get_gate_module(self, layer):
        """Get the MoE gate/router module from a decoder layer.

        Supports both Qwen3-MoE/OLMoE (layer.mlp.gate) and
        Mixtral/Marin (layer.block_sparse_moe.gate).
        """
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            return layer.mlp.gate
        if hasattr(layer, "block_sparse_moe") and hasattr(layer.block_sparse_moe, "gate"):
            return layer.block_sparse_moe.gate
        raise ValueError(
            f"Cannot find gate module in layer {type(layer)}. "
            f"Expected layer.mlp.gate or layer.block_sparse_moe.gate"
        )
