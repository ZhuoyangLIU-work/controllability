"""Tests for LoRA target module resolution."""

from src.models.lora_targets import (
    ATTENTION_MODULES,
    FFN_MODULES,
    MIXTRAL_FFN_MODULES,
    resolve_lora_targets,
)


def test_attention_modules():
    """Verify attention module list."""
    assert ATTENTION_MODULES == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_ffn_modules():
    """Verify FFN module list."""
    assert FFN_MODULES == ["up_proj", "down_proj", "gate_proj"]


def test_mixtral_ffn_modules():
    """Verify Mixtral FFN module list."""
    assert MIXTRAL_FFN_MODULES == ["w1", "w2", "w3"]


def test_resolve_attention_only():
    """attention_only should return only attention modules."""
    targets = resolve_lora_targets("attention_only")
    assert targets == ATTENTION_MODULES
    assert "up_proj" not in targets
    assert "gate_proj" not in targets


def test_resolve_attention_mlp():
    """attention_mlp should return attention + FFN modules for standard families."""
    targets = resolve_lora_targets("attention_mlp")
    assert targets == ATTENTION_MODULES + FFN_MODULES
    assert "q_proj" in targets
    assert "up_proj" in targets
    assert "gate_proj" in targets


def test_resolve_attention_mlp_mixtral():
    """attention_mlp with Mixtral family should use w1/w2/w3."""
    targets = resolve_lora_targets("attention_mlp", "mixtral")
    assert targets == ATTENTION_MODULES + MIXTRAL_FFN_MODULES
    assert "w1" in targets
    assert "w2" in targets
    assert "w3" in targets
    assert "up_proj" not in targets


def test_resolve_attention_mlp_marin_moe():
    """attention_mlp with marin_moe family should use w1/w2/w3."""
    targets = resolve_lora_targets("attention_mlp", "marin_moe")
    assert targets == ATTENTION_MODULES + MIXTRAL_FFN_MODULES


def test_resolve_attention_only_ignores_family():
    """attention_only should return same modules regardless of model_family."""
    assert resolve_lora_targets("attention_only", "mixtral") == ATTENTION_MODULES
    assert resolve_lora_targets("attention_only", "marin_moe") == ATTENTION_MODULES


def test_resolve_unknown_raises():
    """Unknown lora_target should raise ValueError."""
    try:
        resolve_lora_targets("unknown")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
