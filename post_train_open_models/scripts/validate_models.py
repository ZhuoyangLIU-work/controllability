"""Phase 0: Validate all models — verify params, aux loss, LoRA targets, DPO VRAM.

This script is a gating check: if it fails, the experiment cannot proceed.
Run before any training to catch configuration issues early.
"""

import json
import logging
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from src.models.lora_targets import ATTENTION_MODULES, FFN_MODULES, MIXTRAL_FFN_MODULES
from src.models.router_config import find_router_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MARIN_CKPT_BASE = "/zfs/projects/students/zyliu-forestpub/llm_sparsity_alignment/runs/model_copies/control_from_checkpoint_copy"

MODELS = [
    {"model_id": "Qwen/Qwen3-4B-Base", "quantization": "4bit", "is_moe": False, "model_family": "qwen3"},
    {"model_id": "Qwen/Qwen3-30B-A3B-Base", "quantization": "4bit", "is_moe": True, "model_family": "qwen3"},
    {"model_id": "Qwen/Qwen3-8B-Base", "quantization": "4bit", "is_moe": False, "model_family": "qwen3"},
    {"model_id": "allenai/OLMoE-1B-7B-0924", "quantization": "none", "is_moe": True, "model_family": "olmoe"},
    {"model_id": "allenai/OLMo-1B-hf", "quantization": "none", "is_moe": False, "model_family": "olmo"},
    {"model_id": f"{MARIN_CKPT_BASE}/dense/dense_300m__src-3007ef__step-7629", "quantization": "none", "is_moe": False, "model_family": "marin_dense"},
    {"model_id": f"{MARIN_CKPT_BASE}/moe/moe_300m__src-f26139__step-1000", "quantization": "none", "is_moe": True, "model_family": "marin_moe"},
    {"model_id": f"{MARIN_CKPT_BASE}/dense/dense_150m__src-4dbdfb__step-11444", "quantization": "none", "is_moe": False, "model_family": "marin_dense"},
    {"model_id": f"{MARIN_CKPT_BASE}/moe/moe_150m__src-acb2b4__step-7000", "quantization": "none", "is_moe": True, "model_family": "marin_moe"},
]


def validate_model(model_id: str, quantization: str, is_moe: bool, model_family: str = "") -> dict:
    """Run all validation checks for a single model."""
    logger.info(f"{'='*60}")
    logger.info(f"Validating: {model_id} (quant={quantization}, moe={is_moe}, family={model_family})")
    logger.info(f"{'='*60}")

    results = {"model_id": model_id, "checks": {}}

    # 1. Load model
    if quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_config,
            device_map="auto", torch_dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", torch_dtype=torch.bfloat16,
        )

    # 2. Print gate/router parameters
    logger.info("Gate/router parameter names:")
    gate_params = []
    for name, param in model.named_parameters():
        if "gate" in name or "router" in name:
            gate_params.append(f"  {name}: {param.shape}")
            logger.info(f"  {name}: {param.shape}")
    results["checks"]["gate_params"] = gate_params

    # 3. Verify router param detection (MoE only)
    if is_moe:
        router_params = find_router_params(model)
        expected_layers = len(model.model.layers) if hasattr(model, "model") else 0
        logger.info(f"Router params found: {len(router_params)} (expected: {expected_layers})")
        assert len(router_params) == expected_layers, (
            f"Expected {expected_layers} router params, found {len(router_params)}"
        )
        results["checks"]["router_param_count"] = len(router_params)

        # 4. Test output_router_logits
        model.config.output_router_logits = True
        dummy_input = torch.randint(0, 1000, (1, 32)).to(model.device)
        with torch.no_grad():
            outputs = model(dummy_input)
        assert hasattr(outputs, "router_logits"), "Model did not return router_logits"
        assert outputs.router_logits is not None, "router_logits is None"
        logger.info(f"router_logits: {len(outputs.router_logits)} layers, "
                     f"shape={outputs.router_logits[0].shape}")
        results["checks"]["router_logits_ok"] = True

        # Read num_experts from config
        results["checks"]["num_experts"] = getattr(model.config, "num_experts", getattr(model.config, "num_local_experts", None))
        results["checks"]["num_experts_per_tok"] = model.config.num_experts_per_tok

    # 5. Test LoRA targeting
    ffn = MIXTRAL_FFN_MODULES if model_family in {"mixtral", "marin_moe"} else FFN_MODULES
    for target_name, modules in [("attention_only", ATTENTION_MODULES),
                                  ("attention_mlp", ATTENTION_MODULES + ffn)]:
        lora_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=modules, bias="none", task_type="CAUSAL_LM",
        )
        try:
            peft_model = get_peft_model(model, lora_config)
            trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in peft_model.parameters())
            logger.info(f"LoRA ({target_name}): {trainable:,} trainable / {total:,} total "
                        f"({100*trainable/total:.2f}%)")
            results["checks"][f"lora_{target_name}_trainable"] = trainable
            # Clean up
            del peft_model
        except Exception as e:
            logger.error(f"LoRA ({target_name}) failed: {e}")
            results["checks"][f"lora_{target_name}_error"] = str(e)

    # 6. VRAM report
    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / 1e9
        logger.info(f"Peak VRAM: {peak_vram:.1f} GB")
        results["checks"]["peak_vram_gb"] = peak_vram

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return results


def validate_dpo_vram(model_id: str, quantization: str) -> dict:
    """
    Validate that QLoRA DPO adapter stacking fits in 48GB A40 VRAM.
    """
    logger.info(f"DPO VRAM validation for {model_id}")
    torch.cuda.reset_peak_memory_stats()

    # Load base model
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )

    # Create dummy SFT adapter
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        sft_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=ATTENTION_MODULES, bias="none", task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, sft_config)
        sft_path = f"{tmpdir}/sft_adapter"
        peft_model.save_pretrained(sft_path)
        del peft_model
        torch.cuda.empty_cache()

        # Reload and stack adapters
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_config,
            device_map="auto", torch_dtype=torch.bfloat16,
        )
        model = PeftModel.from_pretrained(model, sft_path, adapter_name="sft")
        dpo_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=ATTENTION_MODULES, bias="none", task_type="CAUSAL_LM",
        )
        model.add_adapter("dpo", dpo_config)

    # Run 1 step with policy adapter
    model.set_adapter("dpo")
    dummy_input = torch.randint(0, 1000, (2, 128)).to(model.device)
    policy_out = model(dummy_input, labels=dummy_input)
    policy_out.loss.backward()

    # Reference forward pass with SFT adapter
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

    del model
    torch.cuda.empty_cache()

    return {"peak_vram_gb": peak_vram_gb, "needs_precompute": needs_precompute}


if __name__ == "__main__":
    results = {}

    for model_cfg in MODELS:
        try:
            results[model_cfg["model_id"]] = validate_model(**model_cfg)
        except Exception as e:
            logger.error(f"FAILED: {model_cfg['model_id']}: {e}")
            results[model_cfg["model_id"]] = {"error": str(e)}

    # DPO VRAM validation for QLoRA models only
    for model_id in ["Qwen/Qwen3-30B-A3B-Base", "Qwen/Qwen3-4B-Base"]:
        try:
            results[f"{model_id}_dpo"] = validate_dpo_vram(model_id, "4bit")
        except Exception as e:
            logger.error(f"DPO VRAM FAILED: {model_id}: {e}")
            results[f"{model_id}_dpo"] = {"error": str(e)}

    # Save results
    with open("validation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Validation complete. Results saved to validation_results.json")

    # Check for failures
    failures = [k for k, v in results.items() if "error" in v]
    if failures:
        logger.error(f"FAILURES: {failures}")
        sys.exit(1)
