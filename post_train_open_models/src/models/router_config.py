"""MoE router freeze/unfreeze/staged configuration.

Router parameter identification uses exact suffix matching on `.mlp.gate.weight`
to distinguish routers from expert SwiGLU gate_proj parameters:
  - Router:     model.layers.{L}.mlp.gate.weight         (matches)
  - Expert FFN: model.layers.{L}.mlp.experts.{E}.gate_proj.weight  (excluded)
"""

import logging

import torch
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

# Exact router parameter suffix — shared across Qwen3-MoE and OLMoE
ROUTER_PARAM_SUFFIX = ".mlp.gate.weight"


def configure_router(model, router_cfg: DictConfig):
    """
    Apply router freezing strategy:
      R1 (frozen):  all router params frozen
      R2 (unfrozen): all router params trainable
      R3 (staged):  start unfrozen; RouterStagingCallback freezes at midpoint
    """
    router_params = find_router_params(model)
    assert len(router_params) > 0, (
        f"No router params found. Expected params ending with '{ROUTER_PARAM_SUFFIX}'. "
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


def find_router_params(model) -> list[torch.nn.Parameter]:
    """
    Find all MoE router/gate parameters by exact suffix match.

    Matches: model.layers.5.mlp.gate.weight         (router)
    Excludes: model.layers.5.mlp.experts.3.gate_proj.weight  (expert FFN)
    Excludes: any LoRA adapter params
    """
    router_params = []
    for name, param in model.named_parameters():
        if name.endswith(ROUTER_PARAM_SUFFIX) and "lora" not in name:
            router_params.append(param)
    return router_params
