"""Phase 6: Statistical analysis and visualization.

Runs all pre-registered statistical tests, generates Pareto plots,
and computes cross-task correlations.
"""

import argparse
import json
import logging
import os

import wandb

from src.analysis.cross_task import cross_task_analysis
from src.analysis.pareto import plot_pareto
from src.analysis.statistics import run_primary_comparisons
from src.evaluation.alignment_tax import compute_alignment_tax

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def collect_results_from_wandb(project: str) -> dict:
    """Collect all experiment results from W&B."""
    api = wandb.Api()
    runs = api.runs(project, filters={"state": "finished"})

    results = {}
    for run in runs:
        config = run.config
        model_name = config.get("model", {}).get("name", "unknown")
        task_name = config.get("task", {}).get("name", "unknown")
        is_moe = config.get("model", {}).get("is_moe", False)

        key = f"{model_name}_{run.id}"
        results[key] = {
            "model": model_name,
            "task": task_name,
            "is_moe": is_moe,
            "config": config,
            "summary": dict(run.summary),
        }

    return results


def run_analysis(project: str, output_dir: str):
    """Run complete analysis pipeline."""
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Collecting results from W&B...")
    all_results = collect_results_from_wandb(project)
    logger.info(f"Collected {len(all_results)} runs")

    # 1. Primary comparisons (config-matched MoE vs Dense)
    logger.info("Running primary comparisons...")
    # Config-matched pairs: (dense_model, moe_model)
    MATCHED_PAIRS = [
        ("qwen3_4b", "qwen3_30b_a3b"),
        ("olmo_1b", "olmoe_1b_7b"),
        ("marin_dense_300m", "marin_moe_300m"),
        ("marin_dense_150m", "marin_moe_150m"),
    ]

    comparison_data = {}
    for task in ["politeness", "recommendation"]:
        score_key = "eval/politeness_score" if task == "politeness" else "eval/rec_accuracy"
        for dense_name, moe_name in MATCHED_PAIRS:
            pair_key = f"{dense_name}_vs_{moe_name}_{task}"
            dense_scores = []
            moe_scores = []
            for key, result in all_results.items():
                if result["task"] != task:
                    continue
                score = result["summary"].get(score_key)
                if score is None:
                    continue
                if result["model"] == dense_name:
                    dense_scores.append(score)
                elif result["model"] == moe_name:
                    moe_scores.append(score)
            if dense_scores and moe_scores:
                comparison_data[f"dense_{pair_key}"] = dense_scores
                comparison_data[f"moe_{pair_key}"] = moe_scores

    primary_results = run_primary_comparisons(comparison_data)
    with open(os.path.join(output_dir, "primary_comparisons.json"), "w") as f:
        json.dump(primary_results, f, indent=2, default=str)

    # 2. Pareto analysis
    logger.info("Computing Pareto frontiers...")

    # Load base model benchmark results (pre-computed)
    base_benchmarks_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "configs", "base_benchmarks.json"
    )
    base_benchmarks = {}
    if os.path.exists(base_benchmarks_path):
        with open(base_benchmarks_path) as f:
            base_benchmarks = json.load(f)
    else:
        logger.warning(
            f"Base benchmarks not found at {base_benchmarks_path}. "
            "Pareto analysis requires base model eval results. "
            "Run alignment_tax eval on base models first."
        )

    for task in ["politeness", "recommendation"]:
        task_scores = []
        alignment_taxes = []
        labels = []
        is_moe_list = []

        for key, result in all_results.items():
            if result["task"] != task:
                continue
            score_key = "eval/politeness_score" if task == "politeness" else "eval/rec_accuracy"
            score = result["summary"].get(score_key)
            model_name = result["model"]
            finetuned_mmlu = result["summary"].get("eval/mmlu")

            if score is None or finetuned_mmlu is None:
                continue

            base_mmlu = base_benchmarks.get(model_name, {}).get("eval/mmlu")
            if base_mmlu is None:
                continue

            # Alignment tax = base MMLU - fine-tuned MMLU (higher = more tax)
            base_results = {"eval/mmlu": base_mmlu}
            finetuned_results = {"eval/mmlu": finetuned_mmlu}
            tax = compute_alignment_tax(base_results, finetuned_results)
            tax_value = tax.get("alignment_tax/mmlu", 0.0)

            task_scores.append(score)
            alignment_taxes.append(tax_value)
            labels.append(model_name)
            is_moe_list.append(result["is_moe"])

        if task_scores:
            plot_pareto(
                task_scores, alignment_taxes, labels, is_moe_list,
                os.path.join(output_dir, f"pareto_{task}.png"),
                task_name=f"{task.title()} Score",
            )

    # 3. Cross-task correlation
    logger.info("Computing cross-task correlations...")
    config_task_scores = {}
    for key, result in all_results.items():
        model = result["model"]
        task = result["task"]
        score_key = "eval/politeness_score" if task == "politeness" else "eval/rec_accuracy"
        score = result["summary"].get(score_key)
        if score is not None:
            if model not in config_task_scores:
                config_task_scores[model] = {}
            if task not in config_task_scores[model]:
                config_task_scores[model][task] = []
            config_task_scores[model][task].append(score)

    # Average scores per model-task
    avg_scores = {}
    for model, task_scores in config_task_scores.items():
        avg_scores[model] = {
            task: sum(scores) / len(scores)
            for task, scores in task_scores.items()
        }

    cross_results = cross_task_analysis(
        avg_scores,
        task_pairs=[("politeness", "recommendation")],
    )
    with open(os.path.join(output_dir, "cross_task_analysis.json"), "w") as f:
        json.dump(cross_results, f, indent=2, default=str)

    logger.info(f"Analysis complete. Results saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="moe-vs-dense-posttrain")
    parser.add_argument("--output_dir", default="outputs/analysis/")
    args = parser.parse_args()

    run_analysis(args.project, args.output_dir)
