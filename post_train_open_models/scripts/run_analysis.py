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

    # 1. Primary comparisons (MoE vs Dense)
    logger.info("Running primary comparisons...")
    comparison_data = {"moe_politeness": [], "dense_politeness": [],
                       "moe_recommendation": [], "dense_recommendation": []}

    for key, result in all_results.items():
        task = result["task"]
        is_moe = result["is_moe"]
        score = result["summary"].get("eval/politeness_score",
                result["summary"].get("eval/rec_accuracy"))
        if score is None:
            continue

        group = f"{'moe' if is_moe else 'dense'}_{task}"
        if group in comparison_data:
            comparison_data[group].append(score)

    primary_results = run_primary_comparisons(comparison_data)
    with open(os.path.join(output_dir, "primary_comparisons.json"), "w") as f:
        json.dump(primary_results, f, indent=2, default=str)

    # 2. Pareto analysis
    logger.info("Computing Pareto frontiers...")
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
            mmlu = result["summary"].get("eval/mmlu")
            if score is not None and mmlu is not None:
                # Alignment tax = base MMLU - fine-tuned MMLU (higher = more tax)
                task_scores.append(score)
                alignment_taxes.append(max(0, 0.5 - mmlu))  # placeholder base=0.5
                labels.append(result["model"])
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
