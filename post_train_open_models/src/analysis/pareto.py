"""Pareto frontier analysis: task score vs alignment tax.

Identifies configurations that are Pareto-optimal (no other config
scores better on both task performance AND capability retention).
"""

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def compute_pareto_frontier(
    task_scores: list[float],
    alignment_taxes: list[float],
    labels: list[str],
) -> list[int]:
    """
    Find indices of Pareto-optimal points.
    Optimizing: maximize task_score, minimize alignment_tax.
    """
    n = len(task_scores)
    is_pareto = [True] * n

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j has better task score AND lower alignment tax
            if (task_scores[j] >= task_scores[i] and
                alignment_taxes[j] <= alignment_taxes[i] and
                (task_scores[j] > task_scores[i] or alignment_taxes[j] < alignment_taxes[i])):
                is_pareto[i] = False
                break

    pareto_indices = [i for i in range(n) if is_pareto[i]]
    logger.info(f"Pareto frontier: {len(pareto_indices)}/{n} points")
    return pareto_indices


def plot_pareto(
    task_scores: list[float],
    alignment_taxes: list[float],
    labels: list[str],
    is_moe: list[bool],
    output_path: str,
    task_name: str = "Task Score",
):
    """Plot Pareto frontier with MoE vs Dense distinction."""
    fig, ax = plt.subplots(figsize=(10, 7))

    task_arr = np.array(task_scores)
    tax_arr = np.array(alignment_taxes)
    moe_arr = np.array(is_moe)

    # Plot MoE and dense points separately
    ax.scatter(
        tax_arr[moe_arr], task_arr[moe_arr],
        c="tab:blue", marker="^", s=80, label="MoE", alpha=0.7,
    )
    ax.scatter(
        tax_arr[~moe_arr], task_arr[~moe_arr],
        c="tab:orange", marker="o", s=80, label="Dense", alpha=0.7,
    )

    # Highlight Pareto frontier
    pareto_idx = compute_pareto_frontier(task_scores, alignment_taxes, labels)
    pareto_tax = [alignment_taxes[i] for i in pareto_idx]
    pareto_score = [task_scores[i] for i in pareto_idx]

    # Sort by tax for line
    sorted_pairs = sorted(zip(pareto_tax, pareto_score))
    if sorted_pairs:
        px, py = zip(*sorted_pairs)
        ax.plot(px, py, "k--", alpha=0.5, label="Pareto frontier")

    # Label Pareto points
    for i in pareto_idx:
        ax.annotate(
            labels[i], (alignment_taxes[i], task_scores[i]),
            fontsize=7, alpha=0.8,
            xytext=(5, 5), textcoords="offset points",
        )

    ax.set_xlabel("Alignment Tax (capability drop)")
    ax.set_ylabel(task_name)
    ax.set_title(f"Pareto Frontier: {task_name} vs Alignment Tax")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Pareto plot to {output_path}")
