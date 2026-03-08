"""MoE router freeze/unfreeze/staged configuration.

Router parameter identification uses exact suffix matching to distinguish
routers from expert SwiGLU gate_proj parameters:
  - Qwen3-MoE/OLMoE: model.layers.{L}.mlp.gate.weight
  - Mixtral (Marin):  model.layers.{L}.block_sparse_moe.gate.weight
  - Excluded:         model.layers.{L}.mlp.experts.{E}.gate_proj.weight
"""

import logging

import torch
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

# Router parameter suffixes — covers Qwen3-MoE/OLMoE and Mixtral (Marin)
ROUTER_PARAM_SUFFIXES = (
    ".mlp.gate.weight",
    ".block_sparse_moe.gate.weight",
)


def is_router_param(name: str) -> bool:
    """Check if a parameter name matches any known router suffix."""
    return any(name.endswith(s) for s in ROUTER_PARAM_SUFFIXES)


def configure_router(model, router_cfg: DictConfig):
    """
    Apply router freezing strategy:
      R1 (frozen):  all router params frozen
      R2 (unfrozen): all router params trainable
      R3 (staged):  start unfrozen; RouterStagingCallback freezes at midpoint
    """
    router_params = find_router_params(model)
    assert len(router_params) > 0, (
        f"No router params found. Expected params ending with one of "
        f"{ROUTER_PARAM_SUFFIXES}. "
        f"Run scripts/validate_models.py to inspect model parameter names."
    )

    if router_cfg.strategy == "frozen":
        for p in router_params:
            p.requires_grad = False
    elif router_cfg.strategy in ("unfrozen", "staged"):
        for p in router_params:
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown router strategy: {router_cfg.strategy}")

    logger.info(
        f"Router config: strategy={router_cfg.strategy}, "
        f"num_router_params={len(router_params)}"
    )


def get_num_experts(model) -> int:
    """Get the number of MoE experts from model config.
    Qwen3-MoE and OLMoE use 'num_experts'; some models use 'num_local_experts'."""
    cfg = model.config
    if hasattr(cfg, "num_experts"):
        return cfg.num_experts
    if hasattr(cfg, "num_local_experts"):
        return cfg.num_local_experts
    raise AttributeError(
        f"{type(cfg).__name__} has neither 'num_experts' nor 'num_local_experts'"
    )


def find_router_params(model) -> list[torch.nn.Parameter]:
    """
    Find all MoE router/gate parameters by exact suffix match.

    Matches: model.layers.5.mlp.gate.weight              (Qwen3-MoE/OLMoE)
    Matches: model.layers.5.block_sparse_moe.gate.weight (Mixtral/Marin)
    Excludes: model.layers.5.mlp.experts.3.gate_proj.weight  (expert FFN)
    Excludes: any LoRA adapter params
    """
    router_params = []
    for name, param in model.named_parameters():
        if is_router_param(name) and "lora" not in name:
            router_params.append(param)
    return router_params
