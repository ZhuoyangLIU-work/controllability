"""Tests for activation capture/injection hooks and PEFT unwrapping."""

import torch
import torch.nn as nn

from src.steering.hooks import ResidualStreamHooks


class FakeDecoderLayer(nn.Module):
    """Minimal decoder layer for testing."""

    def __init__(self, hidden_size=32):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        return self.linear(x)


class FakeModel(nn.Module):
    """Minimal model with decoder layers."""

    def __init__(self, num_layers=3, hidden_size=32):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            FakeDecoderLayer(hidden_size) for _ in range(num_layers)
        ])
        self.hidden_size = hidden_size

    def forward(self, input_ids=None, **kwargs):
        x = torch.randn(1, 4, self.hidden_size, device=input_ids.device if input_ids is not None else "cpu")
        for layer in self.model.layers:
            x = layer(x)
        return x


class FakePeftWrapped(nn.Module):
    """Simulates a PEFT-wrapped model (one level of wrapping)."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)


class FakeDoublePeftWrapped(nn.Module):
    """Simulates double PEFT wrapping (multi-adapter)."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = FakePeftWrapped(base_model)

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)


def test_get_decoder_layers_unwrapped():
    """Should find layers in a plain model."""
    model = FakeModel(num_layers=3)
    hooks = ResidualStreamHooks(model)
    assert len(hooks._hooks) == 3
    hooks.remove_hooks()


def test_get_decoder_layers_single_peft():
    """Should unwrap single PEFT wrapper."""
    base = FakeModel(num_layers=4)
    wrapped = FakePeftWrapped(base)
    hooks = ResidualStreamHooks(wrapped)
    assert len(hooks._hooks) == 4
    hooks.remove_hooks()


def test_get_decoder_layers_double_peft():
    """Should unwrap multi-level PEFT wrappers."""
    base = FakeModel(num_layers=2)
    double_wrapped = FakeDoublePeftWrapped(base)
    hooks = ResidualStreamHooks(double_wrapped)
    assert len(hooks._hooks) == 2
    hooks.remove_hooks()


def test_capture_mode():
    """Capture mode should record activations."""
    model = FakeModel(num_layers=3, hidden_size=16)
    hooks = ResidualStreamHooks(model)

    inputs = {"input_ids": torch.randint(0, 100, (1, 4))}
    with hooks.capture_mode():
        acts = hooks.capture(inputs)

    assert len(acts) == 3, f"Expected 3 layers, got {len(acts)}"
    for layer_idx, tensor in acts.items():
        assert isinstance(tensor, torch.Tensor)

    hooks.remove_hooks()


def test_capture_not_active_outside_context():
    """Capture should not be active outside context manager."""
    model = FakeModel(num_layers=2, hidden_size=16)
    hooks = ResidualStreamHooks(model)

    assert not hooks._capturing

    with hooks.capture_mode():
        assert hooks._capturing

    assert not hooks._capturing
    hooks.remove_hooks()


def test_injection_mode():
    """Injection mode should modify activations."""
    model = FakeModel(num_layers=3, hidden_size=16)
    hooks = ResidualStreamHooks(model)

    # Capture baseline
    inputs = {"input_ids": torch.randint(0, 100, (1, 4))}
    with hooks.capture_mode():
        baseline = hooks.capture(inputs)

    # Inject a steering vector at layer 1
    steering_vec = torch.ones(1, 4, 16) * 10.0
    with hooks.injection_mode({1: steering_vec}):
        with hooks.capture_mode():
            steered = hooks.capture(inputs)

    # Layer 1 output should differ from baseline
    # (and layer 2 should too since it depends on layer 1)
    assert not torch.allclose(baseline[1], steered[1], atol=1.0), \
        "Injection should modify layer output"

    hooks.remove_hooks()


def test_capture_accepts_pre_tokenized():
    """capture() should accept dict with input_ids, not raw strings."""
    model = FakeModel(num_layers=2, hidden_size=16)
    hooks = ResidualStreamHooks(model)

    # Should work with dict input
    inputs = {"input_ids": torch.randint(0, 100, (1, 4))}
    with hooks.capture_mode():
        acts = hooks.capture(inputs)
    assert len(acts) == 2

    hooks.remove_hooks()


def test_remove_hooks():
    """remove_hooks should clear all registered hooks."""
    model = FakeModel(num_layers=3, hidden_size=16)
    hooks = ResidualStreamHooks(model)
    assert len(hooks._hooks) == 3

    hooks.remove_hooks()
    assert len(hooks._hooks) == 0
