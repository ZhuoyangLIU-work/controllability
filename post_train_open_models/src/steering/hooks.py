"""Forward hooks for residual stream activation capture and steering vector injection.

Hook position: after each layer's full residual add (post-attention + post-FFN).
This is the output of each transformer block / decoder layer.

Hooks are always registered but gated by mode flags. Use context managers
to activate capture or injection modes:
    with hooks.capture_mode():
        acts = hooks.capture(tokenized_inputs)
    with hooks.injection_mode(vectors):
        output = model.generate(...)

capture() accepts pre-tokenized inputs (dict with input_ids),
NOT raw strings. The caller (e.g. CAASteeringEngine) handles tokenization.

Robustly unwraps PEFT wrappers regardless of depth.
"""

import logging
from contextlib import contextmanager
from functools import partial

import torch

logger = logging.getLogger(__name__)


class ResidualStreamHooks:
    def __init__(self, model):
        self.model = model
        self.captured = {}
        self.injections = {}
        self._capturing = False
        self._injecting = False
        self._hooks = []
        self._register_hooks()

    @contextmanager
    def capture_mode(self):
        """Enable activation capture for the duration of the context."""
        self._capturing = True
        self.captured = {}
        try:
            yield
        finally:
            self._capturing = False

    @contextmanager
    def injection_mode(self, injections: dict[int, torch.Tensor]):
        """Enable steering vector injection for the duration of the context."""
        self.injections = injections
        self._injecting = True
        try:
            yield
        finally:
            self._injecting = False
            self.injections = {}

    def capture(self, inputs: dict) -> dict[int, torch.Tensor]:
        """
        Run a forward pass and return captured activations per layer.

        Args:
            inputs: Pre-tokenized inputs dict with 'input_ids' (and optionally
                    'attention_mask'). Caller handles tokenization.
        """
        with torch.no_grad():
            self.model(**inputs)
        return dict(self.captured)

    def _register_hooks(self):
        layers = self._get_decoder_layers()
        for idx, layer in enumerate(layers):
            hook = layer.register_forward_hook(
                partial(self._hook_fn, layer_idx=idx)
            )
            self._hooks.append(hook)
        logger.info(f"Registered residual stream hooks on {len(layers)} layers")

    def _hook_fn(self, module, input, output, layer_idx):
        hidden = output[0] if isinstance(output, tuple) else output

        if self._capturing:
            self.captured[layer_idx] = hidden.detach().cpu()

        if self._injecting and layer_idx in self.injections:
            steering_vec = self.injections[layer_idx].to(hidden.device)
            hidden = hidden + steering_vec
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

    def _get_decoder_layers(self):
        """
        Get the list of transformer decoder layers.
        Both Qwen3 and OLMoE/OLMo: model.model.layers

        Robustly unwraps PEFT wrappers regardless of depth:
        PeftModel -> PeftModelBase -> base model -> inner model -> layers.
        """
        model = self.model
        while hasattr(model, "base_model"):
            model = model.base_model
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        raise ValueError(
            f"Cannot find decoder layers in {type(self.model)}. "
            f"After unwrapping, got {type(model)} with attributes: "
            f"{[a for a in dir(model) if not a.startswith('_')]}"
        )

    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        logger.info("Removed all residual stream hooks")
