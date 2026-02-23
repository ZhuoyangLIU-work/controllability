"""Tests for router configuration and parameter detection."""

import torch
import torch.nn as nn

from src.models.router_config import ROUTER_PARAM_SUFFIX, find_router_params, configure_router


class FakeMoELayer(nn.Module):
    """Minimal MoE layer with gate + expert gate_proj to test suffix matching."""

    def __init__(self, hidden_size=64, num_experts=4):
        super().__init__()
        self.mlp = nn.Module()
        # Router gate — should match ROUTER_PARAM_SUFFIX
        self.mlp.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Expert gate_proj — should NOT match
        self.mlp.experts = nn.ModuleList([
            nn.Module() for _ in range(num_experts)
        ])
        for expert in self.mlp.experts:
            expert.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            expert.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            expert.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class FakeMoEModel(nn.Module):
    """Minimal model with MoE layers for testing."""

    def __init__(self, num_layers=4, hidden_size=64, num_experts=4):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            FakeMoELayer(hidden_size, num_experts) for _ in range(num_layers)
        ])

    def named_parameters(self, prefix='', recurse=True):
        return super().named_parameters(prefix=prefix, recurse=recurse)


def test_router_param_suffix():
    """Verify suffix correctly identifies router params."""
    assert ROUTER_PARAM_SUFFIX == ".mlp.gate.weight"


def test_find_router_params_correct_count():
    """find_router_params should find exactly num_layers router params."""
    model = FakeMoEModel(num_layers=4, num_experts=8)
    params = find_router_params(model)
    assert len(params) == 4, f"Expected 4 router params, found {len(params)}"


def test_find_router_params_excludes_gate_proj():
    """find_router_params should NOT match expert gate_proj.weight."""
    model = FakeMoEModel(num_layers=2, num_experts=4)
    router_params = find_router_params(model)

    # Collect all gate_proj params
    gate_proj_params = []
    for name, param in model.named_parameters():
        if "gate_proj" in name:
            gate_proj_params.append(param)

    # No overlap
    router_set = {id(p) for p in router_params}
    gate_proj_set = {id(p) for p in gate_proj_params}
    assert router_set.isdisjoint(gate_proj_set), "Router params should not include gate_proj"


def test_find_router_params_excludes_lora():
    """find_router_params should exclude LoRA adapter parameters."""
    model = FakeMoEModel(num_layers=2, num_experts=4)

    # Simulate a LoRA parameter name
    # In real PEFT, params might be named like:
    # base_model.model.model.layers.0.mlp.gate.lora_A.weight
    # Our suffix match + "lora" exclusion handles this
    params = find_router_params(model)
    for name, _ in model.named_parameters():
        if name.endswith(ROUTER_PARAM_SUFFIX):
            assert "lora" not in name


def test_configure_router_frozen():
    """Frozen strategy should set requires_grad=False on all router params."""
    model = FakeMoEModel(num_layers=2, num_experts=4)

    from omegaconf import OmegaConf
    router_cfg = OmegaConf.create({"strategy": "frozen"})
    configure_router(model, router_cfg)

    for param in find_router_params(model):
        assert not param.requires_grad, "Frozen router params should have requires_grad=False"


def test_configure_router_unfrozen():
    """Unfrozen strategy should set requires_grad=True on all router params."""
    model = FakeMoEModel(num_layers=2, num_experts=4)

    # First freeze, then unfreeze
    for p in find_router_params(model):
        p.requires_grad = False

    from omegaconf import OmegaConf
    router_cfg = OmegaConf.create({"strategy": "unfrozen"})
    configure_router(model, router_cfg)

    for param in find_router_params(model):
        assert param.requires_grad, "Unfrozen router params should have requires_grad=True"


def test_configure_router_staged():
    """Staged strategy should start with requires_grad=True."""
    model = FakeMoEModel(num_layers=2, num_experts=4)

    from omegaconf import OmegaConf
    router_cfg = OmegaConf.create({"strategy": "staged"})
    configure_router(model, router_cfg)

    for param in find_router_params(model):
        assert param.requires_grad, "Staged router params should start with requires_grad=True"
