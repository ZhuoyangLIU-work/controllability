# Implementation Design: MoE vs. Dense Post-Training

## Stack Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Training framework | HuggingFace TRL + PEFT | Built-in SFTTrainer/DPOTrainer, native QLoRA/LoRA. Custom callbacks for MoE diagnostics. |
| Config management | Hydra + SLURM submitit launcher | Composable YAML configs, built-in multirun sweep, automatic SLURM job submission. |
| Checkpoint storage | LoRA adapters only (~10-50MB each) | Merge with base model on-the-fly for eval/steering. Total storage <50GB. |
| CAA hook position | After each layer's residual add | Standard position from Rimsky et al. Captures full layer computation. |
| Separation | Fully independent from Marin | Own package, own dependencies, own SLURM scripts. No JAX dependency. |

---

## Directory Structure

```
post_train_open_models/
├── proposal_v3.md
├── feedback.md
├── implementation_design.md          # This document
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
│       └── primary_comparison.yaml   # Pre-registered Primary-1 configs only
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/                         # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── politeness.py             # Enron + Intel Polite Guard SFT data
│   │   ├── recommendation.py         # Amazon Reviews TALLRec-style formatting
│   │   ├── dpo_pairs.py              # Embedding-matched DPO pair construction
│   │   └── steering_pairs.py         # CAA contrastive pair generation + validation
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
│   │   ├── dpo.py                    # DPO via TRL DPOTrainer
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
│   ├── prepare_data.py               # Phase 0: download, preprocess, validate all data
│   ├── train_sft.py                  # Phase 1-3: SFT entry point
│   ├── train_dpo.py                  # Phase 4: DPO entry point
│   ├── run_steering.py               # Phase 5: CAA + expert steering
│   ├── run_eval.py                   # Evaluation on any checkpoint
│   ├── run_diagnostics.py            # Post-hoc diagnostic analysis
│   └── run_analysis.py               # Statistical analysis + plots
│
├── slurm/
│   ├── run_experiment.sbatch         # Generic SLURM template (4xA40)
│   └── submit_sweep.sh              # Orchestrate Hydra multirun on SLURM
│
└── tests/
    ├── test_data_loading.py
    ├── test_router_config.py
    ├── test_lora_targets.py
    └── test_steering_hooks.py
```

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

Unified loader that handles both QLoRA (Qwen3) and fp16 (OLMoE/OLMo) paths.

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
    else:  # fp16 for OLMoE/OLMo
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, device_map="auto", torch_dtype=torch.float16,
        )

    # 2. Apply LoRA
    lora_config = LoraConfig(
        r=cfg.lora.r,                   # 16
        lora_alpha=cfg.lora.alpha,       # 32
        lora_dropout=cfg.lora.dropout,   # 0.05
        target_modules=resolve_lora_targets(model, cfg),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # 3. Configure router (MoE only)
    if cfg.is_moe:
        configure_router(model, cfg.router)

    # 4. Enable gradient checkpointing
    model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer
```

### 2. LoRA Target Resolution (`src/models/lora_targets.py`)

Maps the config choice (attention_only vs attention_mlp) to actual module names per model family.

```python
# Qwen3 dense module names
QWEN3_ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
QWEN3_MLP = ["up_proj", "down_proj", "gate_proj"]

# Qwen3 MoE expert module names (inside each expert FFN)
QWEN3_MOE_EXPERT = ["up_proj", "down_proj", "gate_proj"]  # per-expert

# OLMoE module names
OLMOE_ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
OLMOE_EXPERT = ["up_proj", "down_proj", "gate_proj"]

def resolve_lora_targets(model, cfg) -> list[str]:
    """
    Dense attention_mlp:  attention + MLP projections
    MoE arm A (attention_only):  attention projections only (experts frozen)
    MoE arm B (attention_mlp):  attention + activated expert FFN projections
    """
    ...
```

### 3. Router Configuration (`src/models/router_config.py`)

Handles the three router strategies (R1/R2/R3) across model families.

```python
def configure_router(model: PreTrainedModel, router_cfg: RouterConfig):
    """
    R1 (frozen):  set requires_grad=False on all router params
    R2 (unfrozen):  set requires_grad=True on all router params
    R3 (staged):  start unfrozen; RouterStagingCallback freezes at midpoint
    """
    router_params = find_router_params(model)
    # Qwen3-30B-A3B: model.model.layers.*.mlp.gate.weight
    # OLMoE-1B-7B:   model.model.layers.*.mlp.gate.weight

    if router_cfg.strategy == "frozen":
        for p in router_params:
            p.requires_grad = False
    elif router_cfg.strategy == "unfrozen":
        for p in router_params:
            p.requires_grad = True
    elif router_cfg.strategy == "staged":
        # Start unfrozen; callback handles the freeze
        for p in router_params:
            p.requires_grad = True

def find_router_params(model) -> list[torch.nn.Parameter]:
    """Find all MoE router/gate parameters by name pattern."""
    router_params = []
    for name, param in model.named_parameters():
        if "gate" in name and "lora" not in name:
            router_params.append(param)
    return router_params
```

### 4. Routing Diagnostics Callback (`src/training/callbacks.py`)

Custom TRL callback that logs MoE routing statistics every N steps.

```python
class RoutingDiagnosticsCallback(TrainerCallback):
    """
    Logs per-layer routing entropy, expert utilization Gini,
    and decomposed gradient norms during training.
    """
    def __init__(self, model, log_every_n_steps=10):
        self.model = model
        self.log_every = log_every_n_steps
        self._register_routing_hooks()

    def _register_routing_hooks(self):
        """Register forward hooks on MoE gate modules to capture routing decisions."""
        self.routing_logits = {}
        for name, module in self.model.named_modules():
            if self._is_router_module(name, module):
                layer_idx = extract_layer_idx(name)
                module.register_forward_hook(
                    partial(self._capture_routing, layer_idx=layer_idx)
                )

    def _capture_routing(self, module, input, output, layer_idx):
        """Store routing logits/probabilities for entropy computation."""
        # output shape: (batch, seq_len, num_experts) or routing weights
        self.routing_logits[layer_idx] = output.detach()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.global_step % self.log_every != 0:
            return
        metrics = {}
        for layer_idx, logits in self.routing_logits.items():
            probs = torch.softmax(logits, dim=-1)
            # Per-layer routing entropy
            entropy = -(probs * torch.log(probs + 1e-10)).sum(-1).mean()
            metrics[f"routing/entropy_layer_{layer_idx}"] = entropy.item()
            # Expert utilization Gini
            usage = probs.mean(dim=(0, 1))  # average over batch, seq
            gini = compute_gini(usage)
            metrics[f"routing/gini_layer_{layer_idx}"] = gini
        # Decomposed gradient norms
        metrics.update(self._compute_gradient_norms())
        wandb.log(metrics, step=state.global_step)

    def _compute_gradient_norms(self) -> dict:
        router_norm, expert_norm, attn_norm = 0.0, 0.0, 0.0
        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            norm = param.grad.norm().item()
            if "gate" in name:
                router_norm += norm ** 2
            elif any(k in name for k in ["up_proj", "down_proj", "gate_proj"]):
                expert_norm += norm ** 2
            elif any(k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                attn_norm += norm ** 2
        return {
            "grad_norm/router": router_norm ** 0.5,
            "grad_norm/expert": expert_norm ** 0.5,
            "grad_norm/attention": attn_norm ** 0.5,
        }


class RouterStagingCallback(TrainerCallback):
    """For R3 (staged): freeze router params at the training midpoint."""
    def __init__(self, model, total_steps):
        self.model = model
        self.freeze_step = total_steps // 2

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.freeze_step:
            for p in find_router_params(self.model):
                p.requires_grad = False
            logger.info(f"Froze router params at step {state.global_step}")
```

### 5. SFT Training (`src/training/sft.py`)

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

    # Configure auxiliary load-balancing loss
    # (if cfg.training.aux_loss_coef > 0, enable in model config)
    if cfg.model.is_moe and cfg.training.aux_loss_coef > 0:
        model.config.router_aux_loss_coef = cfg.training.aux_loss_coef
        model.config.output_router_logits = True

    # Build callbacks
    callbacks = []
    if cfg.model.is_moe:
        callbacks.append(RoutingDiagnosticsCallback(model))
        if cfg.router.strategy == "staged":
            total_steps = estimate_total_steps(cfg, train_ds)
            callbacks.append(RouterStagingCallback(model, total_steps))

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
        seed=cfg.seed,
        report_to="wandb",
        run_name=cfg.run_name,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )
    trainer.train()

    # Save adapter only
    trainer.save_model(cfg.output_dir)
```

### 6. DPO Training (`src/training/dpo.py`)

```python
@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def train_dpo(cfg: DictConfig):
    # Load base model + best SFT adapter
    model, tokenizer = load_model_and_tokenizer(cfg.model)
    model = PeftModel.from_pretrained(model, cfg.sft_adapter_path)
    model = model.merge_and_unload()  # Merge SFT adapter before applying DPO LoRA

    # Apply fresh LoRA for DPO
    lora_config = LoraConfig(...)
    model = get_peft_model(model, lora_config)

    # Load DPO preference pairs
    train_ds, val_ds = load_politeness_dpo_data(cfg.task)

    # Callbacks (same routing diagnostics)
    callbacks = []
    if cfg.model.is_moe:
        callbacks.append(RoutingDiagnosticsCallback(model))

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
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
```

### 7. CAA Steering (`src/steering/caa.py`)

Baseline dense method applied to both dense and MoE models.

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
            pos_acts = self.hooks.capture(pos_prompt)   # {layer_idx: tensor}
            neg_acts = self.hooks.capture(neg_prompt)
            for layer_idx in pos_acts:
                # Mean over sequence positions (last token or mean)
                diff = pos_acts[layer_idx].mean(dim=1) - neg_acts[layer_idx].mean(dim=1)
                layer_diffs[layer_idx].append(diff)
        # Average over all pairs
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
        self.hooks.set_injection(
            {l: alpha * steering_vectors[l] for l in layers}
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        self.hooks.clear_injection()
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
```

### 8. Expert (De)Activation Steering (`src/steering/expert_steering.py`)

MoE-specific in-expert adaptation method.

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
        """
        hooks = []
        for layer_idx, profile in profiles.items():
            hook = self._make_gate_hook(
                layer_idx, profile, boost_factor, suppress_factor
            )
            gate_module = get_gate_module(model, layer_idx)
            hooks.append(gate_module.register_forward_hook(hook))
        # Generate
        outputs = model.generate(...)
        # Clean up hooks
        for h in hooks:
            h.remove()
        return outputs
```

### 9. Activation Hooks (`src/steering/hooks.py`)

```python
class ResidualStreamHooks:
    """
    Manages forward hooks on transformer layers for activation capture
    and steering vector injection.

    Hook position: after each layer's full residual add (post-attention + post-FFN).
    This is the output of each transformer block / decoder layer.
    """

    def __init__(self, model):
        self.model = model
        self.captured = {}
        self.injections = {}
        self._hooks = []
        self._register_hooks()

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
        # output is typically (hidden_states, ...) or just hidden_states
        hidden = output[0] if isinstance(output, tuple) else output

        # Capture mode
        if self._capture_mode:
            self.captured[layer_idx] = hidden.detach().cpu()

        # Injection mode
        if layer_idx in self.injections:
            steering_vec = self.injections[layer_idx].to(hidden.device)
            hidden = hidden + steering_vec
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

    def _get_decoder_layers(self):
        """Get the list of transformer decoder layers."""
        # Qwen3: model.model.layers
        # OLMo:  model.model.transformer.blocks (or model.model.layers)
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            return self.model.model.layers
        raise ValueError(f"Cannot find decoder layers in {type(self.model)}")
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
def construct_dpo_pairs(cfg) -> Dataset:
    """
    1. Enron-derived: embed all sentences, pair high-score (>0.7) with
       low-score (<0.3) by cosine similarity > 0.6 threshold.
    2. Intel-derived: pair "Polite" with "Impolite" from same domain.
    3. Validate: score all pairs with Intel Polite Guard model,
       discard where chosen_score <= rejected_score.
    """
    # Embed with sentence-transformers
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
    Also prepare ranking evaluation candidates (10 per test user).
    """
    ...
```

---

## Hydra Config Examples

### `configs/config.yaml` (top-level defaults)

```yaml
defaults:
  - model: qwen3_4b
  - task: politeness_sft
  - lora: attention_mlp
  - router: frozen        # ignored for dense models
  - training: sft
  - _self_

seed: 42
output_dir: ${hydra:runtime.cwd}/outputs/${model.name}_${task.name}_${now:%Y%m%d_%H%M%S}
wandb:
  project: "moe-vs-dense-posttrain"
  tags: ["${model.arch}", "${task.name}"]
```

### `configs/model/qwen3_30b_a3b.yaml`

```yaml
name: qwen3_30b_a3b
model_id: Qwen/Qwen3-30B-A3B-Base
model_family: qwen3
arch: moe
is_moe: true
quantization: "4bit"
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
quantization: "none"     # fp16, no QLoRA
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

### Phase 0: Data Preparation
```bash
python scripts/prepare_data.py
# Downloads Enron, Intel Polite Guard, Stanford Politeness, Amazon Reviews
# Constructs DPO pairs with embedding matching
# Generates + validates CAA contrastive pairs
# Outputs: data/ directory with preprocessed HF datasets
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
```

### Phase 2: SFT (Qwen3-8B)
```bash
python scripts/train_sft.py --config-name=config --multirun \
  model=qwen3_8b task=politeness_sft,recommendation_sft \
  training.lr=1e-5,5e-5 training.epochs=1,3,5 seed=42,123,456
```

### Phase 3: SFT (OLMoE/OLMo fp16)
```bash
python scripts/train_sft.py --config-name=config --multirun \
  +sweep=olmoe_sft

python scripts/train_sft.py --config-name=config --multirun \
  model=olmo_1b task=politeness_sft,recommendation_sft \
  training.lr=1e-5,5e-5 training.epochs=1,3,5 seed=42,123,456
```

### Phase 4: DPO
```bash
python scripts/train_dpo.py --config-name=config --multirun \
  model=qwen3_4b,qwen3_30b_a3b training.dpo_beta=0.1,0.3,0.5 \
  sft_adapter_path=<best_sft_checkpoint> seed=42,123,456
```

### Phase 5: Steering
```bash
python scripts/run_steering.py \
  model=qwen3_4b method=caa task=politeness \
  checkpoint=base,sft_best,dpo_best alpha=0.5,1.0,2.0,5.0

python scripts/run_steering.py \
  model=qwen3_30b_a3b method=expert_steering task=politeness \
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

Hydra's submitit launcher auto-generates and submits SLURM jobs for each config in the sweep — no manual job scripting needed.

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
quantization: 4bit | fp16
phase: primary | sweep | extension
```

Logged metrics per step:
- `train/loss`, `eval/loss`
- `routing/entropy_layer_*` (MoE only)
- `routing/gini_layer_*` (MoE only)
- `grad_norm/router`, `grad_norm/expert`, `grad_norm/attention`
- `eval/politeness_score` or `eval/rec_accuracy`

---

## Testing Strategy

```
tests/
├── test_data_loading.py       # Verify data formats, pair construction
├── test_router_config.py      # Verify freeze/unfreeze/staged on small model
├── test_lora_targets.py       # Verify correct modules selected per model
└── test_steering_hooks.py     # Verify hook capture/injection on small model
```

Run with a small model (e.g., GPT-2 or a tiny Qwen variant) to validate the pipeline before committing to full sweeps.

---

## Open Items for Future Resolution

1. **Qwen3 MoE router module naming:** Verify the exact parameter names for router/gate weights in `Qwen/Qwen3-30B-A3B-Base`. Determine from model architecture inspection in Phase 0.
2. **OLMoE MoE layer structure:** Similarly verify OLMoE's gate module path and how routing probabilities are exposed.
3. **TRL + router aux loss integration:** Verify that `model.config.output_router_logits = True` correctly adds the MoE auxiliary load-balancing loss to the TRL training objective. May need a custom loss wrapper.
4. **Sentence-transformer model choice for DPO pairs:** Default to `all-MiniLM-L6-v2`; validate pair quality before committing to full DPO training.
