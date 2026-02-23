"""Expert utilization diagnostics: Gini coefficient and usage histograms.

Gini coefficient measures inequality in expert usage:
- 0 = perfectly uniform (all experts used equally)
- 1 = maximally unequal (one expert handles everything)
"""

import torch


def compute_gini(counts: torch.Tensor) -> float:
    """Compute Gini coefficient from a distribution of counts/frequencies."""
    sorted_counts = torch.sort(counts)[0]
    n = len(sorted_counts)
    index = torch.arange(1, n + 1, dtype=torch.float, device=counts.device)
    return (2 * (index * sorted_counts).sum() / (n * sorted_counts.sum()) - (n + 1) / n).item()


def compute_expert_usage(
    router_logits: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """
    Compute expert usage counts from router logits.

    Args:
        router_logits: shape (num_tokens, num_experts)
        top_k: number of experts selected per token

    Returns:
        Normalized usage frequencies per expert.
    """
    num_experts = router_logits.shape[-1]
    probs = torch.softmax(router_logits.float(), dim=-1)
    _, selected = torch.topk(probs, top_k, dim=-1)

    counts = torch.zeros(num_experts, device=router_logits.device)
    for k in range(top_k):
        counts.scatter_add_(
            0, selected[:, k],
            torch.ones_like(selected[:, k], dtype=torch.float),
        )
    return counts / counts.sum()


def compute_all_layer_utilization(
    all_router_logits: tuple[torch.Tensor, ...],
    top_k: int,
) -> dict[str, float]:
    """Compute per-layer Gini coefficient for all MoE layers."""
    metrics = {}
    for layer_idx, logits in enumerate(all_router_logits):
        usage = compute_expert_usage(logits, top_k)
        metrics[f"routing/gini_layer_{layer_idx}"] = compute_gini(usage)
    return metrics
