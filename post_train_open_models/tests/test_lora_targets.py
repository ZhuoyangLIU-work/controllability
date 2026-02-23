"""Tests for LoRA target module resolution."""

from omegaconf import OmegaConf

from src.models.lora_targets import (
    ATTENTION_MODULES,
    FFN_MODULES,
    resolve_lora_targets,
)


def test_attention_modules():
    """Verify attention module list."""
    assert ATTENTION_MODULES == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_ffn_modules():
    """Verify FFN module list."""
    assert FFN_MODULES == ["up_proj", "down_proj", "gate_proj"]


def test_resolve_attention_only():
    """attention_only should return only attention modules."""
    cfg = OmegaConf.create({"lora": {"target": "attention_only"}})
    targets = resolve_lora_targets(cfg)
    assert targets == ATTENTION_MODULES
    assert "up_proj" not in targets
    assert "gate_proj" not in targets


def test_resolve_attention_mlp():
    """attention_mlp should return attention + FFN modules."""
    cfg = OmegaConf.create({"lora": {"target": "attention_mlp"}})
    targets = resolve_lora_targets(cfg)
    assert targets == ATTENTION_MODULES + FFN_MODULES
    assert "q_proj" in targets
    assert "up_proj" in targets
    assert "gate_proj" in targets


def test_resolve_unknown_raises():
    """Unknown lora_target should raise ValueError."""
    cfg = OmegaConf.create({"lora": {"target": "unknown"}})
    try:
        resolve_lora_targets(cfg)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
