"""Alignment tax evaluation via lm-evaluation-harness.

Measures capability retention after fine-tuning on:
- MMLU (5-shot)
- ARC-Challenge (25-shot)
- HellaSwag (10-shot)
"""

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

BENCHMARK_TASKS = {
    "mmlu": {"task": "mmlu", "num_fewshot": 5},
    "arc_challenge": {"task": "arc_challenge", "num_fewshot": 25},
    "hellaswag": {"task": "hellaswag", "num_fewshot": 10},
}


def run_alignment_tax_eval(
    adapter_path: str | None,
    base_model_id: str,
    output_dir: str,
    tasks: list[str] | None = None,
    batch_size: int = 4,
    quantization: str = "none",
) -> dict:
    """
    Run lm-evaluation-harness on the fine-tuned model (or base model if no adapter).

    Uses the lm_eval CLI with PEFT adapter loading.
    Supports 4-bit quantization for QLoRA models via load_in_4bit.
    """
    tasks = tasks or list(BENCHMARK_TASKS.keys())
    results = {}

    for task_name in tasks:
        task_cfg = BENCHMARK_TASKS[task_name]
        output_path = Path(output_dir) / f"eval_{task_name}.json"

        # Build model_args string
        model_args_parts = [f"pretrained={base_model_id}"]
        if adapter_path:
            model_args_parts.append(f"peft={adapter_path}")
        if quantization == "4bit":
            model_args_parts.append("load_in_4bit=True")
        else:
            model_args_parts.append("dtype=bfloat16")
        model_args = ",".join(model_args_parts)

        cmd = [
            "lm_eval",
            "--model", "hf",
            "--model_args", model_args,
            "--tasks", task_cfg["task"],
            "--num_fewshot", str(task_cfg["num_fewshot"]),
            "--batch_size", str(batch_size),
            "--output_path", str(output_path),
        ]

        logger.info(f"Running alignment tax eval: {task_name}")
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)

            # Parse results
            with open(output_path) as f:
                eval_results = json.load(f)

            # Extract accuracy metric
            task_results = eval_results.get("results", {}).get(task_cfg["task"], {})
            acc = task_results.get("acc,none", task_results.get("acc_norm,none", 0.0))
            results[f"eval/{task_name}"] = acc
            logger.info(f"{task_name}: {acc:.4f}")

        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to run {task_name}: {e.stderr}")
            results[f"eval/{task_name}"] = None
        except FileNotFoundError:
            logger.error(
                "lm_eval CLI not found. Install with: pip install lm-eval"
            )
            results[f"eval/{task_name}"] = None

    return results


def compute_alignment_tax(
    base_results: dict,
    finetuned_results: dict,
) -> dict:
    """Compute alignment tax as the difference between base and fine-tuned scores."""
    tax = {}
    for key in base_results:
        if base_results[key] is not None and finetuned_results.get(key) is not None:
            tax[f"alignment_tax/{key.split('/')[-1]}"] = (
                base_results[key] - finetuned_results[key]
            )
    return tax
