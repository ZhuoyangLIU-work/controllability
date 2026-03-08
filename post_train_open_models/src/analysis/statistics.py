"""Statistical analysis: Wilcoxon tests, BH-FDR correction, ANOVA, Cohen's d.

Implements the pre-registered statistical analysis plan from the proposal.
"""

import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def wilcoxon_signed_rank(
    scores_a: list[float],
    scores_b: list[float],
) -> dict:
    """
    Wilcoxon signed-rank test for paired comparisons.
    Used for Primary-1: MoE vs Dense on the same task.
    """
    stat, pvalue = stats.wilcoxon(scores_a, scores_b)
    effect_size = cohens_d(scores_a, scores_b)
    return {
        "statistic": stat,
        "p_value": pvalue,
        "effect_size_d": effect_size,
        "n": len(scores_a),
    }


def cohens_d(group_a: list[float], group_b: list[float]) -> float:
    """Compute Cohen's d effect size for two groups."""
    a = np.array(group_a)
    b = np.array(group_b)
    pooled_std = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)
    if pooled_std < 1e-10:
        return 0.0
    return (a.mean() - b.mean()) / pooled_std


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """
    Benjamini-Hochberg FDR correction for multiple comparisons.

    Returns list of booleans indicating which tests are significant
    after FDR correction.
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    # BH threshold: p_(i) <= (i/m) * alpha
    thresholds = [(i + 1) / n * alpha for i in range(n)]

    # Find largest k where p_(k) <= threshold
    significant = [False] * n
    max_k = -1
    for k in range(n):
        if sorted_p[k] <= thresholds[k]:
            max_k = k

    # All tests up to max_k are significant
    if max_k >= 0:
        for k in range(max_k + 1):
            original_idx = sorted_indices[k]
            significant[original_idx] = True

    return significant


def kruskal_wallis(*groups: list[float]) -> dict:
    """
    Kruskal-Wallis test for comparing multiple groups.
    Used for Secondary-1: comparing across LoRA/router/aux configs.
    """
    stat, pvalue = stats.kruskal(*groups)
    return {
        "statistic": stat,
        "p_value": pvalue,
        "n_groups": len(groups),
    }


def friedman_test(*groups: list[float]) -> dict:
    """
    Friedman test for repeated measures across multiple conditions.
    Used for comparing router strategies within MoE models.
    """
    stat, pvalue = stats.friedmanchisquare(*groups)
    return {
        "statistic": stat,
        "p_value": pvalue,
        "n_groups": len(groups),
    }


def run_primary_comparisons(
    results: dict[str, list[float]],
) -> dict:
    """
    Run all pre-registered primary comparisons with BH-FDR correction.

    Expected keys in results:
    - 'moe_politeness', 'dense_politeness' (Primary-1)
    - 'moe_recommendation', 'dense_recommendation' (Primary-1)
    """
    comparisons = []
    p_values = []

    # Primary-1: MoE vs Dense per task
    for task in ["politeness", "recommendation"]:
        moe_key = f"moe_{task}"
        dense_key = f"dense_{task}"
        if moe_key in results and dense_key in results:
            result = wilcoxon_signed_rank(results[moe_key], results[dense_key])
            result["comparison"] = f"moe_vs_dense_{task}"
            comparisons.append(result)
            p_values.append(result["p_value"])

    # Apply BH-FDR correction
    if p_values:
        significant = benjamini_hochberg(p_values)
        for comp, sig in zip(comparisons, significant):
            comp["significant_bh"] = sig

    return {
        "comparisons": comparisons,
        "n_tests": len(comparisons),
        "alpha": 0.05,
    }
