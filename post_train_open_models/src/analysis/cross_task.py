"""Cross-task correlation analysis using Spearman rank correlation.

Tests whether MoE vs Dense performance differences generalize across tasks
(politeness and recommendation).
"""

import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def spearman_rank_correlation(
    task1_scores: list[float],
    task2_scores: list[float],
) -> dict:
    """
    Compute Spearman rank correlation between two task score vectors.
    Each element corresponds to the same model configuration.
    """
    corr, pvalue = stats.spearmanr(task1_scores, task2_scores)
    return {
        "spearman_rho": corr,
        "p_value": pvalue,
        "n": len(task1_scores),
    }


def cross_task_analysis(
    results: dict[str, dict[str, float]],
    task_pairs: list[tuple[str, str]],
) -> dict:
    """
    Analyze cross-task correlations for shared configurations.

    Args:
        results: {config_name: {task_name: score}}
        task_pairs: list of (task_a, task_b) to compare
    """
    analyses = {}

    for task_a, task_b in task_pairs:
        scores_a = []
        scores_b = []
        configs = []

        for config_name, task_scores in results.items():
            if task_a in task_scores and task_b in task_scores:
                scores_a.append(task_scores[task_a])
                scores_b.append(task_scores[task_b])
                configs.append(config_name)

        if len(scores_a) >= 3:
            corr_result = spearman_rank_correlation(scores_a, scores_b)
            corr_result["configs"] = configs
            analyses[f"{task_a}_vs_{task_b}"] = corr_result
            logger.info(
                f"Cross-task {task_a} vs {task_b}: "
                f"rho={corr_result['spearman_rho']:.3f}, "
                f"p={corr_result['p_value']:.4f}"
            )
        else:
            logger.warning(
                f"Insufficient data for {task_a} vs {task_b}: "
                f"only {len(scores_a)} shared configs"
            )

    return analyses


def compute_config_rankings(
    results: dict[str, dict[str, float]],
    tasks: list[str],
) -> dict[str, list[tuple[str, float]]]:
    """Rank configurations by performance on each task."""
    rankings = {}
    for task in tasks:
        task_scores = [
            (config, scores.get(task, float("-inf")))
            for config, scores in results.items()
            if task in scores
        ]
        task_scores.sort(key=lambda x: -x[1])
        rankings[task] = task_scores
    return rankings
