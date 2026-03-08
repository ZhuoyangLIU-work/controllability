"""Decomposed gradient norm computation for MoE models.

Separates gradient L2 norms into:
- Router parameters (mlp.gate.weight)
- Expert FFN parameters (up_proj, down_proj, gate_proj, w1, w2, w3)
- Attention parameters (q_proj, k_proj, v_proj, o_proj)
- Other parameters (embeddings, layernorm, etc.)
"""

from src.models.router_config import is_router_param


def compute_decomposed_gradient_norms(model) -> dict[str, float]:
    """
    Decompose gradient L2 norms into component groups.
    Uses mutually exclusive patterns to avoid double-counting.
    """
    router_sq, expert_sq, attn_sq, other_sq = 0.0, 0.0, 0.0, 0.0

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        norm_sq = param.grad.norm().item() ** 2

        if is_router_param(name):
            router_sq += norm_sq
        elif any(k in name for k in ["up_proj", "down_proj", "gate_proj",
                                      ".w1.", ".w2.", ".w3."]):
            expert_sq += norm_sq
        elif any(k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            attn_sq += norm_sq
        else:
            other_sq += norm_sq

    return {
        "grad_norm/router": router_sq ** 0.5,
        "grad_norm/expert": expert_sq ** 0.5,
        "grad_norm/attention": attn_sq ** 0.5,
        "grad_norm/other": other_sq ** 0.5,
    }
