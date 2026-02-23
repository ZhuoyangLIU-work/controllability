# Implementation Design v3: MoE vs. Dense Post-Training

**Changes from v2:** Fixed 1 runtime bug (ResidualStreamHooks missing tokenizer), 5 design issues (forward-wrapping vs gradient checkpointing, DPO VRAM validation, PEFT model unwrapping, OLMoE DPO in execution flow, checkpoint→DPO sweep integration), 4 minor issues (greater_is_better, bf16/fp16 consistency, num_experts from model.config, W&B run grouping). All 12 v1 items remain fixed. All 6 v2 items + 4 minor items are now addressed.

---

## Stack Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Training framework | HuggingFace TRL + PEFT | Built-in SFTTrainer/DPOTrainer, native QLoRA/LoRA. Custom callbacks for MoE diagnostics. |
| Config management | Hydra + SLURM submitit launcher | Composable YAML configs, built-in multirun sweep, automatic SLURM job submission. |
| Checkpoint storage | LoRA adapters only (~10-50MB each) | Merge with base model on-the-fly for eval/steering. Total storage <50GB. |
| CAA hook position | After each layer's residual add | Standard position from Rimsky et al. Captures full layer computation. |
| Separation | Fully independent from Marin | Own package, own dependencies, own SLURM scripts. No JAX dependency. |

---

## Resolved: Model Architecture Details

Verified via source code inspection of `modeling_qwen3_moe.py` and `modeling_olmoe.py`.

### Router/Gate Parameter Names

| Model | Router param pattern | Shape | Expert FFN pattern | Expert FFN shape |
|-------|---------------------|-------|-------------------|-----------------|
| Qwen3-30B-A3B | `model.layers.{L}.mlp.gate.weight` | [128, 2048] | `model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight` | [768, 2048] / [2048, 768] |
| OLMoE-1B-7B | `model.layers.{L}.mlp.gate.weight` | [64, 2048] | `model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight` | [1024, 2048] / [2048, 1024] |

L = layer index (0-47 for Qwen3, 0-15 for OLMoE). E = expert index (0-127 for Qwen3, 0-63 for OLMoE).

Both routers are `nn.Linear(hidden_size, num_experts, bias=False)`. Both use softmax-before-top-K routing.

### Aux Loss Integration

Both models support `output_router_logits` and `router_aux_loss_coef` natively. When enabled:
1. Each MoE block returns `(hidden_states, router_logits)`.
2. The model's `forward()` computes `load_balancing_loss_func(router_logits, ...)` (Switch Transformer auxiliary loss).
3. The combined loss `CE_loss + router_aux_loss_coef * aux_loss` is returned in `outputs.loss`.
4. TRL's SFTTrainer consumes `outputs.loss` directly — **no custom code needed**. SFTTrainer also logs `outputs.aux_loss` as a separate metric automatically.

**To enable:** `model.config.output_router_logits = True` and `model.config.router_aux_loss_coef = 0.01`.

### Decoder Layer Access

Both model families: `model.model.layers` returns the `nn.ModuleList` of decoder layers.

---

## Directory Structure

```
post_train_open_models/
├── proposal_v3.md
├── feedback.md
├── implementation_design_v3.md       # This document
│
├── pyproject.toml                    # Package definition + dependencies
├── .env.example                      # Template for HF_TOKEN, WANDB_API_KEY
│
├── configs/                          # Hydra config tree
│   ├── config.yaml                   # Top-level defaults
│   │
│   ├── model/                        # Model loading configs
│   │   ├── qwen3_4b.yaml            # Dense-small, QLoRA
│   │   ├── qwen3_30b_a3b.yaml       # MoE, QLoRA
│   │   ├── qwen3_8b.yaml            # Dense-large, QLoRA
│   │   ├── olmoe_1b_7b.yaml         # MoE, fp16
│   │   └── olmo_1b.yaml             # Dense, fp16
│   │
│   ├── task/                         # Task-specific data + eval configs
│   │   ├── politeness_sft.yaml
│   │   ├── politeness_dpo.yaml
│   │   └── recommendation_sft.yaml
│   │
│   ├── lora/                         # LoRA target selection
│   │   ├── attention_only.yaml       # MoE Arm A: q,k,v,o only
│   │   └── attention_mlp.yaml        # Dense + MoE Arm B: q,k,v,o + FFN
│   │
│   ├── router/                       # MoE router freezing strategy
│   │   ├── frozen.yaml               # R1: all router params frozen
│   │   ├── unfrozen.yaml             # R2: all router params trainable
│   │   └── staged.yaml               # R3: unfrozen first half, frozen second half
│   │
│   ├── training/                     # Training hyperparameters
│   │   ├── default.yaml              # Shared: batch size, seq len, grad ckpt
│   │   ├── sft.yaml                  # SFT-specific: epochs, LR grid
│   │   └── dpo.yaml                  # DPO-specific: beta, LR
│   │
│   └── sweep/                        # Multirun sweep definitions
│       ├── qwen3_moe_sft.yaml        # Full 72-config MoE sweep
│       ├── qwen3_dense_sft.yaml      # 6-config dense sweep
│       ├── olmoe_sft.yaml            # Reduced OLMoE sweep
│       ├── olmoe_dpo.yaml            # [NEW] OLMoE/OLMo DPO sweep
│       └── primary_comparison.yaml   # Pre-registered Primary-1 configs only
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/                         # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── politeness.py             # Enron + Intel Polite Guard SFT data
│   │   ├── recommendation.py         # Amazon Reviews TALLRec-style formatting + ranking candidates
│   │   ├── dpo_pairs.py              # Embedding-matched politeness DPO pair construction
│   │   ├── steering_pairs.py         # CAA politeness contrastive pair generation + validation
│   │   └── sentiment_pairs.py        # Sentiment CAA sanity check pairs (100 pairs)
│   │
│   ├── models/                       # Model loading and configuration
│   │   ├── __init__.py
│   │   ├── loader.py                 # Unified model/tokenizer loading (QLoRA or fp16)
│   │   ├── router_config.py          # Router freeze/unfreeze/staged logic
│   │   └── lora_targets.py           # LoRA target module resolution per model family
│   │
│   ├── training/                     # Training pipelines
│   │   ├── __init__.py
│   │   ├── sft.py                    # SFT via TRL SFTTrainer
│   │   ├── dpo.py                    # DPO via TRL DPOTrainer (politeness only)
│   │   └── callbacks.py              # Routing diagnostics callback + router staging
│   │
│   ├── steering/                     # Activation steering (inference-time)
│   │   ├── __init__.py
│   │   ├── caa.py                    # Contrastive Activation Addition (dense + MoE)
│   │   ├── expert_steering.py        # Expert (De)Activation (MoE only)
│   │   └── hooks.py                  # Forward hooks for activation capture/injection
│   │
│   ├── evaluation/                   # Evaluation pipelines
│   │   ├── __init__.py
│   │   ├── politeness_eval.py        # Intel Polite Guard scorer + ConvoKit strategies
│   │   ├── recommendation_eval.py    # Binary accuracy + ranking (Hit@K, NDCG@10)
│   │   └── alignment_tax.py          # MMLU, ARC, HellaSwag via lm-evaluation-harness
│   │
│   ├── diagnostics/                  # MoE-specific diagnostics
│   │   ├── __init__.py
│   │   ├── routing_entropy.py        # Per-layer routing entropy computation
│   │   ├── expert_utilization.py     # Gini coefficient, usage histograms
│   │   ├── gradient_norms.py         # Decomposed gradient norms (router/expert/attn)
│   │   └── loss_landscape.py         # 2D random-direction loss surface (Li et al. 2018)
│   │
│   └── analysis/                     # Statistical analysis and visualization
│       ├── __init__.py
│       ├── statistics.py             # Wilcoxon, BH-FDR, ANOVA, Cohen's d
│       ├── pareto.py                 # Pareto frontier: task score vs alignment tax
│       └── cross_task.py             # Spearman rank correlation across tasks
│
├── scripts/                          # Entry points (Hydra-powered)
│   ├── validate_models.py            # Phase 0: verify model params, aux loss, LoRA targets, DPO VRAM
│   ├── prepare_data.py               # Phase 0: download, preprocess, validate all data
│   ├── train_sft.py                  # Phase 1-3: SFT entry point
│   ├── train_dpo.py                  # Phase 4: DPO entry point
│   ├── select_best_checkpoint.py     # Query W&B, output Hydra override files for DPO
│   ├── run_steering.py               # Phase 5: CAA + expert steering
│   ├── run_eval.py                   # Evaluation on any checkpoint (incl. alignment tax)
│   ├── run_diagnostics.py            # Post-hoc diagnostic analysis
│   └── run_analysis.py               # Statistical analysis + plots
│
├── slurm/
│   ├── run_experiment.sbatch         # Generic SLURM template (1 GPU per job)
│   └── submit_sweep.sh              # Orchestrate Hydra multirun on SLURM
│
└── tests/
    ├── test_data_loading.py
    ├── test_router_config.py
    ├── test_lora_targets.py
    └── test_steering_hooks.py
```

**Changes from v2:**
- Added `configs/sweep/olmoe_dpo.yaml` (OLMoE/OLMo DPO sweep)
- `select_best_checkpoint.py` now outputs Hydra override files (not just JSON)
- `validate_models.py` now includes DPO VRAM validation step

---

## Key Dependencies

```toml
[project]
name = "post-train-moe-dense"
requires-python = ">=3.10"

[project.dependencies]
# Core
torch = ">=2.2"
transformers = ">=4.45"
trl = ">=0.12"
peft = ">=0.13"
bitsandbytes = ">=0.44"
accelerate = ">=1.0"

# Data
datasets = ">=3.0"
sentence-transformers = ">=3.0"      # DPO pair embedding matching

# Evaluation
lm-eval = ">=0.4.5"                  # Alignment tax benchmarks
convokit = ">=3.0"                   # Politeness strategies
scikit-learn = ">=1.4"               # Metrics

# Config + tracking
hydra-core = ">=1.3"
hydra-submitit-launcher = ">=1.2"    # SLURM integration
wandb = ">=0.18"

# Analysis
scipy = ">=1.12"                     # Statistical tests
matplotlib = ">=3.8"
seaborn = ">=0.13"

# Diagnostics (optional)
# muon-optimizer                     # Phase 7 only
```

---

## Component Designs

### 1. Model Loading (`src/models/loader.py`)

Unified loader that handles both QLoRA (Qwen3) and fp16/bf16 (OLMoE/OLMo) paths.

**Changed from v2:** OLMoE/OLMo now loaded in bf16 (not fp16) for dtype consistency with training's `bf16=True` compute. Eliminates the fp16-weights-with-bf16-compute mismatch flagged in review v2 §8.

```python
def load_model_and_tokenizer(cfg: ModelConfig) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    cfg.quantization: "4bit" | "none"
    cfg.model_id: HuggingFace model ID
    cfg.model_family: "qwen3" | "olmoe" | "olmo"
    cfg.is_moe: bool
    """
    # 1. Load base model
    if cfg.quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, quantization_config=bnb_config,
            device_map="auto", torch_dtype=torch.bfloat16,
        )
    else:  # bf16 for OLMoE/OLMo (changed from fp16 in v2)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, device_map="auto", torch_dtype=torch.bfloat16,
        )

    # 2. Configure MoE aux loss (before LoRA, so model.config is clean)
    if cfg.is_moe:
        model.config.output_router_logits = True  # Always enable for diagnostics

    # 3. Apply LoRA
    lora_config = LoraConfig(
        r=cfg.lora.r,                   # 16
        lora_alpha=cfg.lora.alpha,       # 32
        lora_dropout=cfg.lora.dropout,   # 0.05
        target_modules=resolve_lora_targets(model, cfg),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # 4. Configure router (MoE only)
    if cfg.is_moe:
        configure_router(model, cfg.router)

    # 5. Enable gradient checkpointing
    model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer
```

### 2. LoRA Target Resolution (`src/models/lora_targets.py`)

Maps the config choice (attention_only vs attention_mlp) to actual module names per model family.

```python
# Shared across Qwen3 (dense and MoE) and OLMoE/OLMo
ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
FFN_MODULES = ["up_proj", "down_proj", "gate_proj"]  # SwiGLU FFN in all model families

def resolve_lora_targets(model, cfg) -> list[str]:
    """
    Dense attention_mlp:  attention + MLP projections
    MoE arm A (attention_only):  attention projections only (experts frozen)
    MoE arm B (attention_mlp):  attention + expert FFN projections

    For MoE arm B, PEFT will apply LoRA to all expert submodules matching
    the target names (e.g., all experts' up_proj across all layers).
    """
    if cfg.lora_target == "attention_only":
        return ATTENTION_MODULES
    elif cfg.lora_target == "attention_mlp":
        return ATTENTION_MODULES + FFN_MODULES
    else:
        raise ValueError(f"Unknown lora_target: {cfg.lora_target}")
```

### 3. Router Configuration (`src/models/router_config.py`)

Uses exact parameter name pattern `mlp.gate.weight` to avoid matching expert `gate_proj` params.

```python
# Exact router parameter pattern — shared across Qwen3-MoE and OLMoE.
# Router: model.layers.{L}.mlp.gate.weight  (shape [num_experts, hidden_size])
# Expert SwiGLU gate: model.layers.{L}.mlp.experts.{E}.gate_proj.weight
# The pattern ".mlp.gate.weight" matches only the router, NOT gate_proj.
ROUTER_PARAM_SUFFIX = ".mlp.gate.weight"


def configure_router(model: PreTrainedModel, router_cfg: RouterConfig):
    """
    R1 (frozen):  set requires_grad=False on all router params
    R2 (unfrozen):  set requires_grad=True on all router params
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
    elif router_cfg.strategy == "unfrozen":
        for p in router_params:
            p.requires_grad = True
    elif router_cfg.strategy == "staged":
        for p in router_params:
            p.requires_grad = True
        # RouterStagingCallback handles the midpoint freeze


def find_router_params(model) -> list[torch.nn.Parameter]:
    """
    Find all MoE router/gate parameters by exact suffix match.
    Matches: model.layers.5.mlp.gate.weight (router)
    Excludes: model.layers.5.mlp.experts.3.gate_proj.weight (expert FFN)
    Excludes: any LoRA adapter params
    """
    router_params = []
    for name, param in model.named_parameters():
        if name.endswith(ROUTER_PARAM_SUFFIX) and "lora" not in name:
            router_params.append(param)
    return router_params
```

### 4. Routing Diagnostics Callback (`src/training/callbacks.py`)

**Changed from v2:**
- Replaced forward monkey-patching with TRL trainer subclass that captures `router_logits` from `compute_loss` output. This avoids gradient checkpointing conflicts entirely.
- Added step-gating: only captures router logits on logging steps to avoid 192MB/step memory overhead.
- Gradient norm decomposition unchanged (mutually exclusive patterns with assertion).

```python
class RoutingDiagnosticsCallback(TrainerCallback):
    """
    Logs per-layer routing entropy, expert utilization Gini,
    and decomposed gradient norms during training.

    Router logits are captured via step-gating: only stored on
    logging steps to avoid memory overhead from detached tensors
    on every forward pass.

    Does NOT monkey-patch model.forward — instead, the trainer subclass
    (MoESFTTrainer / MoEDPOTrainer) captures router_logits from the
    model output in compute_loss and passes them to this callback.
    This avoids conflicts with gradient checkpointing.
    """
    def __init__(self, num_experts: int, top_k: int, log_every_n_steps: int = 10):
        self.num_experts = num_experts
        self.top_k = top_k
        self.log_every = log_every_n_steps
        self._should_capture = False
        self._last_router_logits = None

    def on_step_begin(self, args, state, control, **kwargs):
        """Enable capture only on steps where we'll log."""
        self._should_capture = (state.global_step % self.log_every == 0)

    def store_router_logits(self, router_logits):
        """Called by the trainer subclass after compute_loss, only when capture is active."""
        if self._should_capture and router_logits is not None:
            self._last_router_logits = tuple(
                rl.detach() for rl in router_logits
            )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self._last_router_logits is None:
            return

        metrics = {}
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
                counts.scatter_add_(0, selected[:, k], torch.ones_like(selected[:, k], dtype=torch.float))
            counts = counts / counts.sum()
            gini = compute_gini(counts)
            metrics[f"routing/gini_layer_{layer_idx}"] = gini

        # Clear after logging to free memory
        self._last_router_logits = None

        wandb.log(metrics, step=state.global_step)

    def compute_gradient_norms(self, model) -> dict:
        """
        Decompose gradient L2 norms into router, expert FFN, and attention.
        Uses mutually exclusive patterns to avoid double-counting.
        Called by the trainer subclass after backward.
        """
        router_sq, expert_sq, attn_sq, other_sq = 0.0, 0.0, 0.0, 0.0
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            norm_sq = param.grad.norm().item() ** 2

            if name.endswith(ROUTER_PARAM_SUFFIX):
                # Router: model.layers.{L}.mlp.gate.weight
                router_sq += norm_sq
            elif any(k in name for k in ["up_proj", "down_proj"]):
                # Expert/MLP FFN (up_proj, down_proj)
                expert_sq += norm_sq
            elif "gate_proj" in name:
                # Expert/MLP SwiGLU gating (NOT router — router is mlp.gate.weight)
                expert_sq += norm_sq
            elif any(k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                # Attention projections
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
        if self.routing_callback is not None and hasattr(outputs, 'router_logits'):
            self.routing_callback.store_router_logits(outputs.router_logits)

        return (loss, outputs) if return_outputs else loss


class RouterStagingCallback(TrainerCallback):
    """For R3 (staged): freeze router params at the training midpoint."""
    def __init__(self, model, total_steps):
        self.model = model
        self.freeze_step = total_steps // 2
        self._frozen = False

    def on_step_end(self, args, state, control, **kwargs):
        if not self._frozen and state.global_step >= self.freeze_step:
            for p in find_router_params(self.model):
                p.requires_grad = False
            self._frozen = True
            logger.info(f"Froze router params at step {state.global_step}")
```

### 5. SFT Training (`src/training/sft.py`)

**Changed from v2:**
- Uses `MoESFTTrainer` subclass instead of monkey-patching model.forward.
- `greater_is_better` set explicitly based on metric type (review v2 §7).
- `num_experts` / `num_experts_per_tok` read from `model.config` instead of YAML (review v2 §9).
- W&B `group` tag for run grouping (review v2 §10).

```python
@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def train_sft(cfg: DictConfig):
    # Load model + tokenizer
    model, tokenizer = load_model_and_tokenizer(cfg.model)

    # Load task data
    if cfg.task.name == "politeness":
        train_ds, val_ds = load_politeness_sft_data(cfg.task)
    elif cfg.task.name == "recommendation":
        train_ds, val_ds = load_recommendation_sft_data(cfg.task)

    # Configure auxiliary load-balancing loss coefficient
    if cfg.model.is_moe:
        # output_router_logits already set True in loader
        model.config.router_aux_loss_coef = cfg.training.get("aux_loss_coef", 0.0)

    # Build callbacks
    callbacks = []
    routing_callback = None
    if cfg.model.is_moe:
        # Read num_experts from model.config — single source of truth
        routing_callback = RoutingDiagnosticsCallback(
            num_experts=model.config.num_local_experts,
            top_k=model.config.num_experts_per_tok,
        )
        callbacks.append(routing_callback)
        if cfg.router.strategy == "staged":
            total_steps = estimate_total_steps(cfg, train_ds)
            callbacks.append(RouterStagingCallback(model, total_steps))

    # Determine greater_is_better from metric name
    primary_metric = cfg.task.primary_metric
    greater_is_better = "loss" not in primary_metric  # eval_loss -> False, eval/politeness_score -> True

    # Configure trainer
    training_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.training.epochs,
        learning_rate=cfg.training.lr,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=cfg.training.grad_accum,
        max_seq_length=cfg.task.max_seq_len,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=primary_metric,
        greater_is_better=greater_is_better,
        seed=cfg.seed,
        report_to="wandb",
        run_name=cfg.run_name,
    )

    # Use MoE trainer subclass for MoE models, standard SFTTrainer for dense
    TrainerClass = MoESFTTrainer if cfg.model.is_moe else SFTTrainer
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )
    if cfg.model.is_moe:
        trainer_kwargs["routing_callback"] = routing_callback

    trainer = TrainerClass(**trainer_kwargs)
    trainer.train()

    # Save adapter only
    trainer.save_model(cfg.output_dir)

    # Run task-specific evaluation on best checkpoint
    run_task_eval(model, tokenizer, cfg)

    # Run alignment tax evaluation
    run_alignment_tax_eval(cfg.output_dir, cfg.model.model_id, cfg)
```

### 6. DPO Training (`src/training/dpo.py`)

**Changed from v2:**
- Added `precompute_ref_log_probs=True` fallback for Qwen3-30B-A3B if VRAM exceeds limit.
- Uses `MoEDPOTrainer` subclass (same pattern as `MoESFTTrainer`) for router logit capture.
- `greater_is_better` set explicitly.

```python
class MoEDPOTrainer(DPOTrainer):
    """DPOTrainer subclass that captures router_logits safely."""
    def __init__(self, *args, routing_callback: RoutingDiagnosticsCallback = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.routing_callback = routing_callback

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # DPOTrainer's compute_loss is more complex — call super
        result = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        loss, outputs = result if isinstance(result, tuple) else (result, None)

        if self.routing_callback is not None and outputs is not None and hasattr(outputs, 'router_logits'):
            self.routing_callback.store_router_logits(outputs.router_logits)

        return (loss, outputs) if return_outputs else loss


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def train_dpo(cfg: DictConfig):
    """
    DPO training for politeness preference pairs only.
    (Recommendation task uses SFT only — no DPO, per proposal §5.)
    """
    # Load base model
    model, tokenizer = load_model_and_tokenizer_base(cfg.model)  # No LoRA yet

    precompute_ref = False  # Default: compute ref logits online

    if cfg.model.quantization == "4bit":
        # QLoRA path: adapter stacking (cannot merge into quantized weights)
        # Load SFT adapter as the base, add DPO adapter on top
        model = PeftModel.from_pretrained(
            model, cfg.sft_adapter_path, adapter_name="sft"
        )
        # Add a new trainable adapter for DPO
        dpo_lora_config = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=resolve_lora_targets(model, cfg),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model.add_adapter("dpo", dpo_lora_config)
        model.set_adapter("dpo")  # Train the DPO adapter
        model_adapter_name = "dpo"
        ref_adapter_name = "sft"   # Reference model uses the SFT adapter

        # For large MoE models (Qwen3-30B-A3B), precompute ref logits to avoid
        # double KV cache exceeding 48GB A40 VRAM (review v2 §2).
        # validate_models.py Phase 0 test determines if this is needed.
        if cfg.get("precompute_ref_log_probs", False):
            precompute_ref = True
            ref_adapter_name = None  # Will use precomputed logits instead
    else:
        # fp16/bf16 path (OLMoE/OLMo): merge SFT adapter, then apply fresh DPO LoRA
        model = PeftModel.from_pretrained(model, cfg.sft_adapter_path)
        model = model.merge_and_unload()
        dpo_lora_config = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=resolve_lora_targets(model, cfg),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, dpo_lora_config)
        model_adapter_name = None
        ref_adapter_name = None

    # Load politeness DPO preference pairs
    train_ds, val_ds = load_politeness_dpo_data(cfg.task)

    # MoE diagnostics
    callbacks = []
    routing_callback = None
    if cfg.model.is_moe:
        model.config.output_router_logits = True
        routing_callback = RoutingDiagnosticsCallback(
            num_experts=model.config.num_local_experts,
            top_k=model.config.num_experts_per_tok,
        )
        callbacks.append(routing_callback)

    training_args = DPOConfig(
        output_dir=cfg.output_dir,
        beta=cfg.training.dpo_beta,
        learning_rate=cfg.training.lr,
        num_train_epochs=1,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=cfg.training.grad_accum,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=cfg.seed,
        report_to="wandb",
        run_name=cfg.run_name,
        model_adapter_name=model_adapter_name,
        ref_adapter_name=ref_adapter_name,
        precompute_ref_log_probs=precompute_ref,
    )

    TrainerClass = MoEDPOTrainer if cfg.model.is_moe else DPOTrainer
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )
    if cfg.model.is_moe:
        trainer_kwargs["routing_callback"] = routing_callback

    trainer = TrainerClass(**trainer_kwargs)
    trainer.train()
    trainer.save_model(cfg.output_dir)
```

### 7. CAA Steering (`src/steering/caa.py`)

**Changed from v2:** `capture()` now accepts pre-tokenized `input_ids` instead of raw strings. Tokenization handled by `CAASteeringEngine`, keeping `ResidualStreamHooks` free of tokenizer dependency (review v2 §3).

```python
class CAASteeringEngine:
    """Contrastive Activation Addition for both dense and MoE models."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.hooks = ResidualStreamHooks(model)

    def extract_steering_vectors(
        self, contrastive_pairs: list[tuple[str, str]]
    ) -> dict[int, torch.Tensor]:
        """
        For each contrastive pair (positive, negative):
          1. Forward pass positive prompt, capture residual stream after each layer
          2. Forward pass negative prompt, capture residual stream after each layer
          3. Compute difference vector per layer
        Return: mean difference vector per layer.
        """
        layer_diffs = defaultdict(list)
        for pos_prompt, neg_prompt in contrastive_pairs:
            # Tokenize here — hooks.capture() accepts input_ids
            pos_inputs = self.tokenizer(pos_prompt, return_tensors="pt").to(self.model.device)
            neg_inputs = self.tokenizer(neg_prompt, return_tensors="pt").to(self.model.device)
            with self.hooks.capture_mode():
                pos_acts = self.hooks.capture(pos_inputs)
                neg_acts = self.hooks.capture(neg_inputs)
            for layer_idx in pos_acts:
                diff = pos_acts[layer_idx].mean(dim=1) - neg_acts[layer_idx].mean(dim=1)
                layer_diffs[layer_idx].append(diff)
        return {k: torch.stack(v).mean(dim=0) for k, v in layer_diffs.items()}

    def generate_with_steering(
        self,
        prompt: str,
        steering_vectors: dict[int, torch.Tensor],
        alpha: float,
        target_layers: list[int] | None = None,
        **gen_kwargs,
    ) -> str:
        """Generate text with steering vector injected at specified layers."""
        layers = target_layers or list(steering_vectors.keys())
        with self.hooks.injection_mode({l: alpha * steering_vectors[l] for l in layers}):
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
```

### 8. Expert (De)Activation Steering (`src/steering/expert_steering.py`)

MoE-specific in-expert adaptation method. Unchanged from v2.

```python
class ExpertSteeringEngine:
    """
    MoE-specific steering via expert (de)activation.
    Profiles which experts activate differentially on polite vs impolite inputs,
    then boosts/suppresses specific experts at inference.
    """

    def profile_expert_activation(
        self, model, polite_prompts: list[str], impolite_prompts: list[str]
    ) -> dict[int, ExpertProfile]:
        """
        For each MoE layer, compute per-expert average activation frequency
        on polite vs impolite prompts. Return top-K differentially activated
        experts per layer.
        """
        polite_usage = self._compute_expert_usage(model, polite_prompts)
        impolite_usage = self._compute_expert_usage(model, impolite_prompts)
        profiles = {}
        for layer_idx in polite_usage:
            diff = polite_usage[layer_idx] - impolite_usage[layer_idx]
            top_polite = diff.topk(5).indices.tolist()
            top_impolite = (-diff).topk(5).indices.tolist()
            profiles[layer_idx] = ExpertProfile(
                polite_experts=top_polite,
                impolite_experts=top_impolite,
                diff_scores=diff,
            )
        return profiles

    def steer_generation(
        self, model, prompt: str, profiles: dict,
        boost_factor: float = 2.0, suppress_factor: float = 0.1,
    ) -> str:
        """
        At inference, modify gating logits before top-K selection:
        - Boost polite-linked experts by adding to their gate logits
        - Suppress impolite-linked experts by subtracting from their gate logits
        Uses temporary hooks, cleaned up after generation.
        """
        hooks = []
        for layer_idx, profile in profiles.items():
            hook = self._make_gate_hook(
                layer_idx, profile, boost_factor, suppress_factor
            )
            gate_module = get_gate_module(model, layer_idx)
            hooks.append(gate_module.register_forward_hook(hook))
        try:
            outputs = model.generate(...)
        finally:
            for h in hooks:
                h.remove()
        return outputs
```

### 9. Activation Hooks (`src/steering/hooks.py`)

**Changed from v2:**
- `capture()` now accepts pre-tokenized inputs (dict with `input_ids`) instead of raw strings. This removes the `self.tokenizer` dependency that would have crashed at runtime (review v2 §3).
- `_get_decoder_layers()` uses a `while hasattr(model, 'base_model')` loop for robust PEFT unwrapping regardless of wrapping depth (review v2 §4).

```python
class ResidualStreamHooks:
    """
    Manages forward hooks on transformer layers for activation capture
    and steering vector injection.

    Hook position: after each layer's full residual add (post-attention + post-FFN).
    This is the output of each transformer block / decoder layer.

    Hooks are always registered but gated by mode flags. Use context managers
    to activate capture or injection modes:
        with hooks.capture_mode():
            acts = hooks.capture(tokenized_inputs)
        with hooks.injection_mode(vectors):
            output = model.generate(...)

    Note: capture() accepts pre-tokenized inputs (dict with input_ids),
    NOT raw strings. The caller (e.g. CAASteeringEngine) handles tokenization.
    """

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
        """Register hooks on each decoder layer's output."""
        layers = self._get_decoder_layers()
        for idx, layer in enumerate(layers):
            hook = layer.register_forward_hook(
                partial(self._hook_fn, layer_idx=idx)
            )
            self._hooks.append(hook)

    def _hook_fn(self, module, input, output, layer_idx):
        """Capture activations and optionally inject steering vector."""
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
        PeftModel → PeftModelBase → base model → inner model → layers.
        """
        model = self.model
        # Unwrap all PEFT layers (handles single-adapter, multi-adapter, nested)
        while hasattr(model, 'base_model'):
            model = model.base_model
        # Now model should be the raw HF model (e.g. Qwen3ForCausalLM)
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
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
```

### 10. Data Preparation

#### Politeness SFT (`src/data/politeness.py`)

```python
def load_politeness_sft_data(cfg) -> tuple[Dataset, Dataset]:
    """
    1. Enron Email Politeness: subsample sentences with score > 0.7
       Format: "Respond politely to the following: {context}" -> {polite_sentence}
    2. Intel Polite Guard: "Polite" class examples
    Mix both sources, split into train/val.
    """
    enron_ds = load_enron_high_politeness(min_score=0.7, max_samples=10_000)
    intel_ds = load_intel_polite_guard(split="train", label="Polite")
    combined = concatenate_datasets([enron_ds, intel_ds]).shuffle(seed=cfg.seed)
    split = combined.train_test_split(test_size=0.1, seed=cfg.seed)
    return split["train"], split["test"]
```

#### DPO Pair Construction (`src/data/dpo_pairs.py`)

```python
def construct_politeness_dpo_pairs(cfg) -> Dataset:
    """
    Construct preference pairs for politeness DPO (politeness only — no
    recommendation DPO per proposal §5).

    1. Enron-derived: embed all sentences, pair high-score (>0.7) with
       low-score (<0.3) by cosine similarity > 0.6 threshold.
    2. Intel-derived: pair "Polite" with "Impolite" from same domain.
    3. Validate: score all pairs with Intel Polite Guard model,
       discard where chosen_score <= rejected_score.
    """
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    # ... matching logic ...
```

#### Recommendation Data (`src/data/recommendation.py`)

```python
def load_recommendation_sft_data(cfg) -> tuple[Dataset, Dataset]:
    """
    Amazon Reviews (Movies & TV) -> TALLRec-style instructions.
    Format:
      User has previously enjoyed: [item_1], ..., [item_k].
      Based on these preferences, would the user enjoy "[candidate]"?
      Answer: Yes/No

    Training set: ~10K instruction examples.
    Held-out: 1K examples for binary evaluation.
    """
    ...


def prepare_ranking_candidates(test_ds: Dataset, full_interactions, k_neg: int = 9) -> Dataset:
    """
    For each test user, generate ranking evaluation candidates:
    - 1 positive item (from test set)
    - k_neg negative items (randomly sampled, not in user's history)

    Returns a dataset where each row is (user_id, candidate_item, label, user_history).
    Used by recommendation_eval.py to compute Hit@1, Hit@5, NDCG@10.
    """
    ...
```

#### Sentiment Pairs (`src/data/sentiment_pairs.py`)

```python
def load_sentiment_steering_pairs() -> list[tuple[str, str]]:
    """
    100 contrastive pairs for sentiment CAA sanity check (proposal §4.3).
    Positive vs. negative opinion prompts.
    If steering fails on sentiment, the infrastructure is broken,
    not the politeness research question.
    """
    ...
```

### 11. Checkpoint Selection (`scripts/select_best_checkpoint.py`)

**Changed from v2:** Now outputs Hydra override files per model for direct consumption by DPO sweep, instead of just a JSON mapping. This solves the "how to pass 3 adapter paths through Hydra multirun" problem (review v2 §6).

```python
def select_best_checkpoints(
    wandb_project: str,
    metric: str,           # e.g. "eval/politeness_score" or "eval/rec_accuracy"
    group_by: list[str],   # e.g. ["model", "task", "lora", "router", "aux_loss"]
    top_k: int = 3,        # Select top-K configs per group for DPO
    output_dir: str = "configs/sweep/generated/",
) -> dict[str, str]:
    """
    Query W&B API for all completed SFT runs.
    For each unique config group, find the run with the best validation metric.
    Return a mapping: config_id -> best adapter path.

    NEW in v3: Also outputs Hydra override files for DPO sweeps.

    For MoE models (top_k=3): generates a sweep YAML like:
        hydra:
          mode: MULTIRUN
          sweeper:
            params:
              sft_adapter_path: path/to/config1,path/to/config2,path/to/config3
              training.dpo_beta: 0.1,0.3,0.5
              seed: 42,123,456

    For dense models (top_k=1): generates a sweep YAML with a single adapter path.

    Output files:
        configs/sweep/generated/dpo_qwen3_30b_a3b.yaml
        configs/sweep/generated/dpo_qwen3_4b.yaml
        configs/sweep/generated/dpo_olmoe_1b_7b.yaml
        configs/sweep/generated/dpo_olmo_1b.yaml
    """
    api = wandb.Api()
    runs = api.runs(wandb_project, filters={"tags": {"$in": ["sft"]}})

    # Group by config, sort by metric, select top-K paths per group
    best_per_group = _group_and_rank(runs, metric, group_by, top_k)

    # Write JSON mapping (for human inspection)
    json_path = os.path.join(output_dir, "best_sft_checkpoints.json")
    with open(json_path, "w") as f:
        json.dump(best_per_group, f, indent=2)

    # Write Hydra override YAML per model (for DPO sweep consumption)
    for model_name, adapter_paths in best_per_group.items():
        yaml_path = os.path.join(output_dir, f"dpo_{model_name}.yaml")
        _write_dpo_sweep_yaml(yaml_path, model_name, adapter_paths)

    return best_per_group


def _write_dpo_sweep_yaml(yaml_path: str, model_name: str, adapter_paths: list[str]):
    """Generate a Hydra sweep YAML for DPO with the selected SFT adapter paths."""
    paths_str = ",".join(adapter_paths)
    content = {
        "defaults": [{"override /model": model_name}],
        "hydra": {
            "mode": "MULTIRUN",
            "sweeper": {
                "params": {
                    "sft_adapter_path": paths_str,
                    "training.dpo_beta": "0.1,0.3,0.5",
                    "seed": "42,123,456",
                }
            }
        }
    }
    with open(yaml_path, "w") as f:
        yaml.dump(content, f, default_flow_style=False)
```

### 12. Phase 0 Model Validation (`scripts/validate_models.py`)

**Changed from v2:** Now includes DPO VRAM validation for Qwen3-30B-A3B (review v2 §2). If adapter stacking exceeds VRAM, sets a flag for `precompute_ref_log_probs=True`.

```python
def validate_model(model_id: str, quantization: str, is_moe: bool):
    """
    For each model in the experiment:
    1. Load model (QLoRA or bf16)
    2. Print all parameter names containing 'gate' or 'router'
    3. Verify find_router_params returns expected count
    4. If MoE: run forward pass with output_router_logits=True, check output format
    5. Apply LoRA with attention_only and attention_mlp configs, verify correct targets
    6. Run 1 training step with aux loss enabled, verify it appears in loss
    7. Report VRAM usage
    """
    ...


def validate_dpo_vram(model_id: str, quantization: str):
    """
    NEW in v3: Validate that QLoRA DPO adapter stacking fits in 48GB A40 VRAM.

    1. Load quantized base model
    2. Load an SFT adapter (or create a dummy one)
    3. Stack a DPO adapter on top
    4. Run 1 DPO forward + backward step (policy + reference)
    5. Report peak VRAM

    If peak VRAM > 44GB (leaving 4GB safety margin), log a warning and
    recommend setting precompute_ref_log_probs=True in the DPO config.

    Output: validation_results.json with VRAM measurements per model.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, ...),
        device_map="auto",
    )
    # Create dummy SFT adapter
    sft_config = LoraConfig(r=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, sft_config)
    model.save_pretrained("/tmp/dummy_sft_adapter")
    del model
    torch.cuda.empty_cache()

    # Reload and stack
    model = AutoModelForCausalLM.from_pretrained(model_id, ...)
    model = PeftModel.from_pretrained(model, "/tmp/dummy_sft_adapter", adapter_name="sft")
    dpo_config = LoraConfig(r=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model.add_adapter("dpo", dpo_config)

    # Run 1 step with both adapters
    model.set_adapter("dpo")
    dummy_input = torch.randint(0, 1000, (2, 128)).cuda()
    policy_out = model(dummy_input, labels=dummy_input)
    policy_out.loss.backward()

    model.set_adapter("sft")
    with torch.no_grad():
        ref_out = model(dummy_input, labels=dummy_input)

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    logger.info(f"Peak VRAM for DPO on {model_id}: {peak_vram_gb:.1f} GB")

    needs_precompute = peak_vram_gb > 44.0
    if needs_precompute:
        logger.warning(
            f"{model_id} DPO peak VRAM {peak_vram_gb:.1f}GB > 44GB. "
            f"Set precompute_ref_log_probs=True in DPO config."
        )
    return {"peak_vram_gb": peak_vram_gb, "needs_precompute": needs_precompute}


if __name__ == "__main__":
    results = {}
    for model_id, quant, is_moe in [
        ("Qwen/Qwen3-4B-Base", "4bit", False),
        ("Qwen/Qwen3-30B-A3B-Base", "4bit", True),
        ("Qwen/Qwen3-8B-Base", "4bit", False),
        ("allenai/OLMoE-1B-7B-0924", "none", True),
        ("allenai/OLMo-1B-hf", "none", False),
    ]:
        results[model_id] = validate_model(model_id, quant, is_moe)

    # DPO VRAM validation for QLoRA models only
    for model_id in ["Qwen/Qwen3-30B-A3B-Base", "Qwen/Qwen3-4B-Base"]:
        results[f"{model_id}_dpo"] = validate_dpo_vram(model_id, "4bit")

    with open("validation_results.json", "w") as f:
        json.dump(results, f, indent=2)
```

---

## Hydra Config Examples

### `configs/config.yaml` (top-level defaults)

**Changed from v2:** Added W&B `group` for run grouping (review v2 §10). Removed `num_experts`/`num_experts_per_tok` from model YAML configs — read from `model.config` at runtime instead (review v2 §9).

```yaml
defaults:
  - model: qwen3_4b
  - task: politeness_sft
  - lora: attention_mlp
  - router: frozen        # ignored for dense models
  - training: sft
  - _self_

seed: 42
output_dir: >-
  ${hydra:runtime.cwd}/outputs/${model.name}/${task.name}/lr${training.lr}_ep${training.epochs}_${lora.name}_${router.name}_aux${training.aux_loss_coef}_seed${seed}
run_name: "${model.name}_${task.name}_lr${training.lr}_ep${training.epochs}_${lora.name}_${router.name}_seed${seed}"

wandb:
  project: "moe-vs-dense-posttrain"
  group: "${model.name}_${task.name}"    # Groups related runs in W&B UI
  tags: ["${model.arch}", "${task.name}", "${lora.name}", "${router.name}"]
```

### `configs/model/qwen3_30b_a3b.yaml`

**Changed from v2:** Removed `num_experts` and `num_experts_per_tok` — these are now read from `model.config` after loading, eliminating the dual source of truth (review v2 §9).

```yaml
name: qwen3_30b_a3b
model_id: Qwen/Qwen3-30B-A3B-Base
model_family: qwen3
arch: moe
is_moe: true
quantization: "4bit"
# num_experts and num_experts_per_tok read from model.config at runtime
lora:
  r: 16
  alpha: 32
  dropout: 0.05
```

### `configs/model/olmoe_1b_7b.yaml`

```yaml
name: olmoe_1b_7b
model_id: allenai/OLMoE-1B-7B-0924
model_family: olmoe
arch: moe
is_moe: true
quantization: "none"     # bf16, no QLoRA (changed from fp16 in v2)
# num_experts and num_experts_per_tok read from model.config at runtime
lora:
  r: 16
  alpha: 32
  dropout: 0.05
```

### `configs/sweep/qwen3_moe_sft.yaml`

```yaml
# Hydra multirun sweep for full MoE SFT grid
# 72 configs: 2 LR x 3 epochs x 2 LoRA x 3 router x 2 aux_loss
defaults:
  - override /model: qwen3_30b_a3b

hydra:
  mode: MULTIRUN
  sweeper:
    params:
      training.lr: 1e-5, 5e-5
      training.epochs: 1, 3, 5
      lora: attention_only, attention_mlp
      router: frozen, unfrozen, staged
      training.aux_loss_coef: 0.0, 0.01
      seed: 42, 123, 456
  launcher:
    _target_: hydra_plugins.hydra_submitit_launcher.config.SlurmQueueConf
    partition: gpu
    gpus_per_node: 1
    mem_gb: 48
    timeout_min: 60
    constraint: a40
```

### `configs/sweep/olmoe_dpo.yaml` (NEW)

```yaml
# OLMoE/OLMo DPO sweep — strengthens RQ5 quantization confound analysis
# If DPO instability appears on Qwen3 QLoRA but not OLMoE fp16, that's informative.
# ~36 runs at ~8 min each ≈ 5 GPU-hours
defaults:
  - override /task: politeness_dpo

hydra:
  mode: MULTIRUN
  sweeper:
    params:
      model: olmoe_1b_7b, olmo_1b
      training.dpo_beta: 0.1, 0.3, 0.5
      seed: 42, 123, 456
      # sft_adapter_path populated by select_best_checkpoint.py → generated YAML
```

### `configs/sweep/primary_comparison.yaml`

```yaml
# Pre-registered Primary-1 comparison only (no sweep)
# Run this first for the core finding
hydra:
  mode: MULTIRUN
  sweeper:
    params:
      model: qwen3_4b, qwen3_30b_a3b
      task: politeness_sft, recommendation_sft
      seed: 42, 123, 456
# Uses default config values: LR=5e-5, epochs=3, etc.
```

---

## Execution Flow

### Phase 0: Model Validation + Data Preparation
```bash
# Validate all models — verify params, aux loss, LoRA targets, VRAM
# NEW: includes DPO VRAM validation for QLoRA models
python scripts/validate_models.py

# Prepare all data
python scripts/prepare_data.py
# Downloads Enron, Intel Polite Guard, Stanford Politeness, Amazon Reviews
# Constructs DPO pairs with embedding matching
# Generates + validates CAA contrastive pairs (politeness + sentiment)
# Generates ranking evaluation candidates (10 per test user)
# Outputs: data/ directory with preprocessed HF datasets

# Verify SLURM job packing — confirm 4 single-GPU jobs can colocate on one node
sbatch --gres=gpu:a40:1 --wrap="nvidia-smi; sleep 60" &
sbatch --gres=gpu:a40:1 --wrap="nvidia-smi; sleep 60" &
sbatch --gres=gpu:a40:1 --wrap="nvidia-smi; sleep 60" &
sbatch --gres=gpu:a40:1 --wrap="nvidia-smi; sleep 60" &
# Check: squeue -u $USER — all 4 should be on the same node
```

### Phase 1: SFT (Qwen3-4B + MoE)
```bash
# Pre-registered primary comparison first
python scripts/train_sft.py --config-name=config --multirun \
  +sweep=primary_comparison

# Full Qwen3 MoE sweep
python scripts/train_sft.py --config-name=config --multirun \
  +sweep=qwen3_moe_sft

# Full Qwen3 dense sweep
python scripts/train_sft.py --config-name=config --multirun \
  +sweep=qwen3_dense_sft

# Alignment tax eval on all Phase 1 checkpoints
python scripts/run_eval.py --eval_type=alignment_tax --phase=1
```

### Phase 2: SFT (Qwen3-8B)
```bash
python scripts/train_sft.py --config-name=config --multirun \
  model=qwen3_8b task=politeness_sft,recommendation_sft \
  training.lr=1e-5,5e-5 training.epochs=1,3,5 seed=42,123,456

python scripts/run_eval.py --eval_type=alignment_tax --phase=2
```

### Phase 3: SFT (OLMoE/OLMo bf16)
```bash
python scripts/train_sft.py --config-name=config --multirun \
  +sweep=olmoe_sft

python scripts/train_sft.py --config-name=config --multirun \
  model=olmo_1b task=politeness_sft,recommendation_sft \
  training.lr=1e-5,5e-5 training.epochs=1,3,5 seed=42,123,456

python scripts/run_eval.py --eval_type=alignment_tax --phase=3
```

### Phase 3.5: Select Best SFT Checkpoints
```bash
# Query W&B for best SFT adapters
# NEW: outputs Hydra override YAMLs for all models (not just JSON)
python scripts/select_best_checkpoint.py \
  --project=moe-vs-dense-posttrain \
  --metric=eval/politeness_score \
  --top_k=3 \
  --output_dir=configs/sweep/generated/
# Produces:
#   configs/sweep/generated/best_sft_checkpoints.json  (human-readable)
#   configs/sweep/generated/dpo_qwen3_30b_a3b.yaml     (3 adapter paths × 3 β × 3 seeds = 27 runs)
#   configs/sweep/generated/dpo_qwen3_4b.yaml           (1 adapter path × 3 β × 3 seeds = 9 runs)
#   configs/sweep/generated/dpo_olmoe_1b_7b.yaml        (3 adapter paths × 3 β × 3 seeds = 27 runs)
#   configs/sweep/generated/dpo_olmo_1b.yaml            (1 adapter path × 3 β × 3 seeds = 9 runs)
```

### Phase 4: DPO (politeness only)
```bash
# Qwen3 MoE DPO — uses generated sweep config with 3 best SFT adapter paths
python scripts/train_dpo.py --config-name=config --multirun \
  +sweep=generated/dpo_qwen3_30b_a3b

# Qwen3 dense DPO
python scripts/train_dpo.py --config-name=config --multirun \
  +sweep=generated/dpo_qwen3_4b

# NEW in v3: OLMoE/OLMo DPO — strengthens RQ5 quantization confound analysis
# If DPO instability only appears on Qwen3 QLoRA but not OLMoE fp16, informative
python scripts/train_dpo.py --config-name=config --multirun \
  +sweep=generated/dpo_olmoe_1b_7b

python scripts/train_dpo.py --config-name=config --multirun \
  +sweep=generated/dpo_olmo_1b

python scripts/run_eval.py --eval_type=alignment_tax --phase=4
```

### Phase 5: Steering
```bash
# Sentiment CAA sanity check first
python scripts/run_steering.py \
  model=qwen3_4b method=caa task=sentiment \
  checkpoint=base alpha=1.0,2.0

# Politeness CAA on all models and checkpoints
python scripts/run_steering.py \
  model=qwen3_4b,qwen3_30b_a3b,olmoe_1b_7b,olmo_1b method=caa task=politeness \
  checkpoint=base,sft_best,dpo_best alpha=0.5,1.0,2.0,5.0

# Expert (de)activation on MoE models only
python scripts/run_steering.py \
  model=qwen3_30b_a3b,olmoe_1b_7b method=expert_steering task=politeness \
  checkpoint=base,sft_best,dpo_best
```

### Phase 6: Analysis
```bash
python scripts/run_analysis.py  # Statistical tests, Pareto plots, cross-task correlation
```

---

## SLURM Integration

### `slurm/run_experiment.sbatch`

```bash
#!/bin/bash
#SBATCH --job-name=posttrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source /yen/projects/students/zyliu-forestpub/llm_sparsity_alignment/project/post_train_open_models/.env
source activate_env.sh

# Hydra handles config via command line args passed by submitit launcher
python scripts/train_sft.py "$@"
```

**Note on SLURM job packing:** Hydra submitit requests `--gres=gpu:a40:1` per job. The Phase 0 test above verifies that the SLURM partition supports colocating 4 single-GPU jobs on the same node. If the partition enforces exclusive node allocation, fallback: request `--gres=gpu:a40:4 --exclusive` and use a GNU parallel wrapper to run 4 configs concurrently within a single job:

```bash
# Fallback if job packing doesn't work
parallel --jobs 4 --link \
  "CUDA_VISIBLE_DEVICES={1} python scripts/train_sft.py {2}" \
  ::: 0 1 2 3 \
  ::: "model=qwen3_30b_a3b seed=42" "model=qwen3_30b_a3b seed=123" \
      "model=qwen3_30b_a3b seed=456" "model=qwen3_4b seed=42"
```

---

## W&B Tracking Structure

Each run is tagged with:
```
arch: dense | moe
model: qwen3_4b | qwen3_30b_a3b | qwen3_8b | olmoe_1b_7b | olmo_1b
task: politeness | recommendation
method: sft | dpo | caa | expert_steering
lora: attention_only | attention_mlp
router: frozen | unfrozen | staged | n/a
aux_loss: 0.0 | 0.01
quantization: 4bit | bf16
phase: primary | sweep | extension
group: ${model.name}_${task.name}    # NEW: W&B run grouping
```

Logged metrics per step:
- `train/loss`, `eval/loss`, `aux_loss` (MoE only, logged by TRL automatically)
- `routing/entropy_layer_*` (MoE only)
- `routing/gini_layer_*` (MoE only)
- `grad_norm/router`, `grad_norm/expert`, `grad_norm/attention`, `grad_norm/other`
- `eval/politeness_score` or `eval/rec_accuracy`
- `eval/mmlu`, `eval/arc`, `eval/hellaswag` (alignment tax, after training)

---

## Testing Strategy

```
tests/
├── test_data_loading.py       # Verify data formats, pair construction, sentiment pairs
├── test_router_config.py      # Verify freeze/unfreeze/staged; verify find_router_params
│                              # excludes gate_proj and only matches mlp.gate.weight
├── test_lora_targets.py       # Verify correct modules selected per model
└── test_steering_hooks.py     # Verify hook capture/injection; verify context managers
│                              # prevent accidental capture during training;
│                              # verify capture() accepts pre-tokenized inputs (not strings);
│                              # verify _get_decoder_layers unwraps multi-level PEFT
```

Run with a small model (e.g., GPT-2 or a tiny Qwen variant) to validate the pipeline before committing to full sweeps. `scripts/validate_models.py` provides an end-to-end check on the actual target models.

---

## V2 Review Issue Resolution Summary

| # | V2 Issue | Fix in V3 |
|---|----------|-----------|
| 1 | Forward-wrapping conflicts with gradient checkpointing | Replaced forward monkey-patching with `MoESFTTrainer`/`MoEDPOTrainer` subclasses. Router logits captured in `compute_loss` override. Added step-gating (`_should_capture` flag) to avoid 192MB/step memory overhead. |
| 2 | DPO adapter stacking VRAM on Qwen3-30B-A3B | Added `validate_dpo_vram()` to Phase 0 `validate_models.py`. If VRAM > 44GB, sets `precompute_ref_log_probs=True` to precompute reference logits in separate pass. |
| 3 | `ResidualStreamHooks` missing `self.tokenizer` | Changed `capture()` to accept pre-tokenized inputs (dict with `input_ids`). `CAASteeringEngine` handles tokenization. No tokenizer dependency in hooks. |
| 4 | `_get_decoder_layers` PEFT unwrapping depth | Uses `while hasattr(model, 'base_model'): model = model.base_model` loop. Works for single-adapter, multi-adapter (DPO stacking), and merged models. |
| 5 | No OLMoE/OLMo DPO in execution flow | Added OLMoE/OLMo DPO to Phase 4 commands. Added `configs/sweep/olmoe_dpo.yaml`. ~5 GPU-hours, strengthens RQ5. |
| 6 | Checkpoint selector → DPO sweep integration | `select_best_checkpoint.py` now outputs Hydra override YAMLs per model (with adapter paths as multirun params). Phase 4 commands consume generated YAMLs directly. |
| 7 | `load_best_model_at_end` without `greater_is_better` | Set `greater_is_better` explicitly based on metric name (`"loss" not in metric`). |
| 8 | `bf16=True` training on fp16 model weights | OLMoE/OLMo now loaded in `torch.bfloat16` instead of `torch.float16`. All models train in bf16 consistently. |
| 9 | `num_experts` hardcoded in YAML + model.config | Removed `num_experts`/`num_experts_per_tok` from model YAMLs. Read from `model.config.num_local_experts` / `model.config.num_experts_per_tok` at runtime. |
| 10 | No W&B run grouping | Added `wandb.group: "${model.name}_${task.name}"` to top-level config. |
