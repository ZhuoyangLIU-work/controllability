"""Per-layer routing entropy computation for MoE models.

Routing entropy H = -sum(p * log(p)) measures how uniformly the router
distributes tokens across experts. High entropy = uniform distribution,
low entropy = routing collapse.
"""

import torch


def compute_routing_entropy(router_logits: torch.Tensor) -> float:
    """
    Compute routing entropy from router logits.

    Args:
        router_logits: shape (num_tokens, num_experts)

    Returns:
        Mean entropy across all tokens.
    """
    probs = torch.softmax(router_logits.float(), dim=-1)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
    return entropy.mean().item()


def compute_all_layer_entropy(
    all_router_logits: tuple[torch.Tensor, ...],
) -> dict[str, float]:
    """Compute per-layer routing entropy for all MoE layers."""
    metrics = {}
    for layer_idx, logits in enumerate(all_router_logits):
        metrics[f"routing/entropy_layer_{layer_idx}"] = compute_routing_entropy(logits)
    return metrics
