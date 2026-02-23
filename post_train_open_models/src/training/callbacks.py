"""MoE routing diagnostics callback and router staging for SFT training.

RoutingDiagnosticsCallback: Logs per-layer routing entropy, expert utilization
Gini coefficient, and decomposed gradient norms. Step-gated to avoid memory
overhead — only captures router logits on logging steps.

MoESFTTrainer: SFTTrainer subclass that captures router_logits from model
output in compute_loss without monkey-patching model.forward. Safe with
gradient checkpointing.

RouterStagingCallback: For R3 (staged) strategy, freezes router params at
the training midpoint.

Note: These are SFT-only. DPO uses standard DPOTrainer — TRL's DPO internals
don't reliably expose router_logits. DPO still logs aux_loss automatically.
"""

import logging

import torch
import wandb
from transformers import TrainerCallback
from trl import SFTTrainer

from src.models.router_config import ROUTER_PARAM_SUFFIX, find_router_params

logger = logging.getLogger(__name__)


def compute_gini(counts: torch.Tensor) -> float:
    """Compute Gini coefficient from a distribution of counts/frequencies."""
    sorted_counts = torch.sort(counts)[0]
    n = len(sorted_counts)
    index = torch.arange(1, n + 1, dtype=torch.float, device=counts.device)
    return (2 * (index * sorted_counts).sum() / (n * sorted_counts.sum()) - (n + 1) / n).item()


class RoutingDiagnosticsCallback(TrainerCallback):
    """
    Logs per-layer routing entropy, expert utilization Gini,
    and decomposed gradient norms during SFT training.

    Router logits are captured via the MoESFTTrainer subclass, which
    intercepts model outputs in compute_loss. Step-gated: only captures
    on logging steps to avoid memory overhead.
    """

    def __init__(self, num_experts: int, top_k: int, log_every_n_steps: int = 10):
        self.num_experts = num_experts
        self.top_k = top_k
        self.log_every = log_every_n_steps
        self._should_capture = False
        self._last_router_logits = None

    def on_step_begin(self, args, state, control, **kwargs):
        self._should_capture = (state.global_step % self.log_every == 0)

    def store_router_logits(self, router_logits):
        """Called by MoESFTTrainer after compute_loss, only when capture is active."""
        if self._should_capture and router_logits is not None:
            self._last_router_logits = tuple(
                rl.detach() for rl in router_logits
            )

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        metrics = {}

        # Routing diagnostics from captured logits
        if self._last_router_logits is not None:
            for layer_idx, logits in enumerate(self._last_router_logits):
                # logits shape: (batch * seq_len, num_experts)
                probs = torch.softmax(logits.float(), dim=-1)

                # Routing entropy: H = -sum(p * log(p))
                entropy = -(probs * torch.log(probs + 1e-10)).sum(-1).mean()
                metrics[f"routing/entropy_layer_{layer_idx}"] = entropy.item()

                # Expert utilization Gini: based on actual top-K dispatch counts
                _, selected = torch.topk(probs, self.top_k, dim=-1)
                counts = torch.zeros(self.num_experts, device=logits.device)
                for k in range(self.top_k):
                    counts.scatter_add_(
                        0, selected[:, k],
                        torch.ones_like(selected[:, k], dtype=torch.float),
                    )
                counts = counts / counts.sum()
                gini = compute_gini(counts)
                metrics[f"routing/gini_layer_{layer_idx}"] = gini

            # Free memory
            self._last_router_logits = None

        # Gradient norms (always available on logging steps)
        if model is not None:
            grad_metrics = self.compute_gradient_norms(model)
            metrics.update(grad_metrics)

        if metrics:
            wandb.log(metrics, step=state.global_step)

    def compute_gradient_norms(self, model) -> dict:
        """
        Decompose gradient L2 norms into router, expert FFN, and attention.
        Uses mutually exclusive patterns to avoid double-counting.
        """
        router_sq, expert_sq, attn_sq, other_sq = 0.0, 0.0, 0.0, 0.0
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            norm_sq = param.grad.norm().item() ** 2

            if name.endswith(ROUTER_PARAM_SUFFIX):
                router_sq += norm_sq
            elif any(k in name for k in ["up_proj", "down_proj"]):
                expert_sq += norm_sq
            elif "gate_proj" in name:
                # Expert SwiGLU gating — NOT router (router is mlp.gate.weight)
                expert_sq += norm_sq
            elif any(k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                attn_sq += norm_sq
            else:
                other_sq += norm_sq

        return {
            "grad_norm/router": router_sq ** 0.5,
            "grad_norm/expert": expert_sq ** 0.5,
            "grad_norm/attention": attn_sq ** 0.5,
            "grad_norm/other": other_sq ** 0.5,
        }


class MoESFTTrainer(SFTTrainer):
    """
    SFTTrainer subclass that captures router_logits from model output
    without monkey-patching model.forward. Safe with gradient checkpointing.
    """

    def __init__(self, *args, routing_callback: RoutingDiagnosticsCallback = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.routing_callback = routing_callback

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss

        # Capture router logits for diagnostics (only on logging steps)
        if self.routing_callback is not None and hasattr(outputs, "router_logits"):
            self.routing_callback.store_router_logits(outputs.router_logits)

        return (loss, outputs) if return_outputs else loss


class RouterStagingCallback(TrainerCallback):
    """For R3 (staged): freeze router params at the training midpoint."""

    def __init__(self, model, total_steps: int):
        self.model = model
        self.freeze_step = total_steps // 2
        self._frozen = False

    def on_step_end(self, args, state, control, **kwargs):
        if not self._frozen and state.global_step >= self.freeze_step:
            for p in find_router_params(self.model):
                p.requires_grad = False
            self._frozen = True
            logger.info(f"Froze router params at step {state.global_step}")
