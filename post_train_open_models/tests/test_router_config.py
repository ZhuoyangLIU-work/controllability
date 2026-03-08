"""Tests for router configuration and parameter detection."""

import torch
import torch.nn as nn

from src.models.router_config import ROUTER_PARAM_SUFFIXES, is_router_param, find_router_params, configure_router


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


class FakeMixtralMoELayer(nn.Module):
    """Minimal Mixtral-style MoE layer with block_sparse_moe.gate."""

    def __init__(self, hidden_size=64, num_experts=4):
        super().__init__()
        self.block_sparse_moe = nn.Module()
        # Router gate — should match ROUTER_PARAM_SUFFIXES
        self.block_sparse_moe.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Expert FFN — uses w1/w2/w3 naming (should NOT match router)
        self.block_sparse_moe.experts = nn.ModuleList([
            nn.Module() for _ in range(num_experts)
        ])
        for expert in self.block_sparse_moe.experts:
            expert.w1 = nn.Linear(hidden_size, hidden_size, bias=False)
            expert.w2 = nn.Linear(hidden_size, hidden_size, bias=False)
            expert.w3 = nn.Linear(hidden_size, hidden_size, bias=False)


class FakeMixtralModel(nn.Module):
    """Minimal Mixtral model for testing."""

    def __init__(self, num_layers=4, hidden_size=64, num_experts=4):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            FakeMixtralMoELayer(hidden_size, num_experts) for _ in range(num_layers)
        ])


def test_router_param_suffix():
    """Verify suffixes correctly identify router params."""
    assert ".mlp.gate.weight" in ROUTER_PARAM_SUFFIXES
    assert ".block_sparse_moe.gate.weight" in ROUTER_PARAM_SUFFIXES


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

    # Add a fake LoRA submodule on the router gate to simulate PEFT adapter
    gate = model.model.layers[0].mlp.gate
    gate.lora_A = nn.Linear(64, 4, bias=False)
    fake_lora_param = gate.lora_A.weight

    params = find_router_params(model)
    param_ids = {id(p) for p in params}

    # The fake LoRA param should NOT be included (name contains "lora")
    assert id(fake_lora_param) not in param_ids, (
        "find_router_params should exclude LoRA adapter parameters"
    )
    # Real router params should still be found
    assert len(params) == 2, f"Expected 2 router params, found {len(params)}"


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


def test_is_router_param_mixtral():
    """is_router_param should match Mixtral-style block_sparse_moe.gate.weight."""
    assert is_router_param("model.layers.0.block_sparse_moe.gate.weight")
    assert not is_router_param("model.layers.0.block_sparse_moe.experts.0.w1.weight")


def test_find_router_params_mixtral():
    """find_router_params should find routers in Mixtral-style models."""
    model = FakeMixtralModel(num_layers=4, num_experts=8)
    params = find_router_params(model)
    assert len(params) == 4, f"Expected 4 router params, found {len(params)}"


def test_find_router_params_mixtral_excludes_experts():
    """find_router_params should NOT match Mixtral expert w1/w2/w3."""
    model = FakeMixtralModel(num_layers=2, num_experts=4)
    router_params = find_router_params(model)

    expert_params = []
    for name, param in model.named_parameters():
        if any(k in name for k in [".w1.", ".w2.", ".w3."]):
            expert_params.append(param)

    router_set = {id(p) for p in router_params}
    expert_set = {id(p) for p in expert_params}
    assert router_set.isdisjoint(expert_set), "Router params should not include expert w1/w2/w3"


def test_configure_router_frozen_mixtral():
    """Frozen strategy should work on Mixtral-style models."""
    model = FakeMixtralModel(num_layers=2, num_experts=4)

    from omegaconf import OmegaConf
    router_cfg = OmegaConf.create({"strategy": "frozen"})
    configure_router(model, router_cfg)

    for param in find_router_params(model):
        assert not param.requires_grad
