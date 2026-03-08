"""LoRA target module resolution per model family and config choice.

Most model families (Qwen3, OLMoE, OLMo, Llama) share projection names:
  - Attention: q_proj, k_proj, v_proj, o_proj
  - FFN (SwiGLU): up_proj, down_proj, gate_proj

Mixtral (Marin MoE) uses different expert FFN names:
  - FFN: w1 (gate_proj), w2 (down_proj), w3 (up_proj)

For MoE models with attention_mlp, PEFT applies LoRA to all expert submodules
matching the target names (e.g., all experts' up_proj across all layers).
"""

ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
FFN_MODULES = ["up_proj", "down_proj", "gate_proj"]
MIXTRAL_FFN_MODULES = ["w1", "w2", "w3"]

# Model families that use Mixtral-style expert FFN naming
_MIXTRAL_FAMILIES = {"mixtral", "marin_moe"}


def resolve_lora_targets(target: str, model_family: str = "") -> list[str]:
    """
    Resolve LoRA target modules based on target name and model family.

    attention_only: MoE Arm A — attention projections only (experts frozen)
    attention_mlp:  Dense + MoE Arm B — attention + expert FFN projections
    """
    if target == "attention_only":
        return ATTENTION_MODULES
    elif target == "attention_mlp":
        ffn = MIXTRAL_FFN_MODULES if model_family in _MIXTRAL_FAMILIES else FFN_MODULES
        return ATTENTION_MODULES + ffn
    else:
        raise ValueError(f"Unknown lora_target: {target}")
