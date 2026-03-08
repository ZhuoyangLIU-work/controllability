"""Probe script: verify QLoRA router gradient feasibility.

Tests whether toggling requires_grad on quantized MoE router weights
produces valid gradients under each router strategy (frozen/unfrozen/staged).

Run on GPU:
  python scripts/probe_qlora_router.py --model_id Qwen/Qwen3-30B-A3B-Base
  python scripts/probe_qlora_router.py --model_id /path/to/marin_moe_300m

For bf16 models (OLMoE, Marin), use --quantization none.
"""

import argparse
import logging
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.models.lora_targets import ATTENTION_MODULES
from src.models.router_config import find_router_params, is_router_param

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def probe_router_gradients(model_id: str, quantization: str):
    """Load model, apply LoRA, test router gradient flow under each strategy."""
    logger.info(f"Loading {model_id} (quantization={quantization})")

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

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Apply LoRA (attention-only, same as real training)
    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=ATTENTION_MODULES, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Find router params
    router_params = find_router_params(model)
    logger.info(f"Found {len(router_params)} router parameters")

    # Print router param details
    for name, param in model.named_parameters():
        if is_router_param(name):
            logger.info(
                f"  {name}: shape={param.shape}, dtype={param.dtype}, "
                f"requires_grad={param.requires_grad}, "
                f"type={type(param.data).__name__}"
            )

    # Prepare dummy input
    dummy_text = "Please help me with this task."
    inputs = tokenizer(dummy_text, return_tensors="pt").to(model.device)

    results = {}
    for strategy in ["frozen", "unfrozen"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing strategy: {strategy}")
        logger.info(f"{'='*60}")

        # Set router requires_grad
        for p in router_params:
            p.requires_grad = (strategy == "unfrozen")

        # Zero all gradients
        model.zero_grad()

        # Forward + backward
        model.config.output_router_logits = True
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        logger.info(f"Loss: {loss.item():.4f}")

        loss.backward()

        # Check router gradients
        router_grad_found = 0
        router_grad_none = 0
        router_grad_zero = 0
        router_grad_nonzero = 0

        for name, param in model.named_parameters():
            if not is_router_param(name):
                continue
            if param.grad is None:
                router_grad_none += 1
                logger.info(f"  {name}: grad=None (requires_grad={param.requires_grad})")
            else:
                router_grad_found += 1
                grad_norm = param.grad.norm().item()
                if grad_norm < 1e-10:
                    router_grad_zero += 1
                    logger.info(f"  {name}: grad_norm={grad_norm:.2e} (ZERO)")
                else:
                    router_grad_nonzero += 1
                    logger.info(f"  {name}: grad_norm={grad_norm:.2e} (OK)")

        strategy_ok = False
        if strategy == "frozen":
            # Expect: no gradients on router params
            strategy_ok = (router_grad_none == len(router_params))
            if strategy_ok:
                logger.info("PASS: All router grads are None (frozen correctly)")
            else:
                logger.warning(
                    f"UNEXPECTED: {router_grad_found} router params have gradients "
                    f"despite requires_grad=False"
                )
        else:
            # Expect: non-zero gradients on router params
            strategy_ok = (router_grad_nonzero > 0)
            if strategy_ok:
                logger.info(
                    f"PASS: {router_grad_nonzero}/{len(router_params)} router params "
                    f"have non-zero gradients"
                )
            else:
                if router_grad_none == len(router_params):
                    logger.error(
                        "FAIL: All router grads are None despite requires_grad=True. "
                        "QLoRA quantization may prevent gradient flow to base router weights. "
                        "Consider: (1) router=frozen only for QLoRA, "
                        "(2) router-specific LoRA adapter, or "
                        "(3) bf16-only for router ablations."
                    )
                elif router_grad_zero == len(router_params):
                    logger.error(
                        "FAIL: All router gradients are zero. "
                        "Gradient flow exists but produces no useful signal."
                    )
                else:
                    logger.warning(
                        f"PARTIAL: {router_grad_nonzero} non-zero, "
                        f"{router_grad_zero} zero, {router_grad_none} None"
                    )

        results[strategy] = {
            "ok": strategy_ok,
            "grad_found": router_grad_found,
            "grad_none": router_grad_none,
            "grad_zero": router_grad_zero,
            "grad_nonzero": router_grad_nonzero,
        }

    # Also check LoRA param gradients as sanity check
    logger.info(f"\n{'='*60}")
    logger.info("Sanity check: LoRA adapter gradients")
    lora_with_grad = 0
    lora_total = 0
    for name, param in model.named_parameters():
        if "lora" in name and param.requires_grad:
            lora_total += 1
            if param.grad is not None and param.grad.norm().item() > 1e-10:
                lora_with_grad += 1
    logger.info(f"LoRA params with non-zero grad: {lora_with_grad}/{lora_total}")

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Model: {model_id}")
    logger.info(f"Quantization: {quantization}")
    logger.info(f"Router params: {len(router_params)}")

    all_ok = True
    for strategy, result in results.items():
        status = "PASS" if result["ok"] else "FAIL"
        logger.info(f"  {strategy}: {status}")
        if not result["ok"]:
            all_ok = False

    if all_ok:
        logger.info("\nAll router strategies are feasible for this model.")
    else:
        logger.error(
            "\nSome router strategies failed. See details above. "
            "Update configs/model/*.yaml to restrict unsupported strategies."
        )

    del model
    torch.cuda.empty_cache()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probe QLoRA router gradient feasibility")
    parser.add_argument("--model_id", required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--quantization", default="4bit", choices=["4bit", "none"])
    args = parser.parse_args()

    results = probe_router_gradients(args.model_id, args.quantization)

    # Exit with error if any strategy failed
    if not all(r["ok"] for r in results.values()):
        sys.exit(1)
