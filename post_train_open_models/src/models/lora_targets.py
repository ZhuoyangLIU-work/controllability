"""LoRA target module resolution per model family and config choice.

All model families (Qwen3, OLMoE, OLMo) share the same projection names:
  - Attention: q_proj, k_proj, v_proj, o_proj
  - FFN (SwiGLU): up_proj, down_proj, gate_proj

For MoE models with attention_mlp, PEFT applies LoRA to all expert submodules
matching the target names (e.g., all experts' up_proj across all layers).
"""

from omegaconf import DictConfig

ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
FFN_MODULES = ["up_proj", "down_proj", "gate_proj"]


def resolve_lora_targets(cfg: DictConfig) -> list[str]:
    """
    Resolve LoRA target modules based on config choice.

    attention_only: MoE Arm A — attention projections only (experts frozen)
    attention_mlp:  Dense + MoE Arm B — attention + expert FFN projections
    """
    target = cfg.lora_target if hasattr(cfg, "lora_target") else cfg.lora.target

    if target == "attention_only":
        return ATTENTION_MODULES
    elif target == "attention_mlp":
        return ATTENTION_MODULES + FFN_MODULES
    else:
        raise ValueError(f"Unknown lora_target: {target}")
