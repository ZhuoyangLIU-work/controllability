"""Recommendation evaluation: binary accuracy and ranking metrics.

Metrics:
- Binary accuracy: correct Yes/No predictions
- Hit@K: whether the positive item appears in top-K ranked candidates
- NDCG@10: normalized discounted cumulative gain for ranking quality
"""

import logging
import math

import torch
from datasets import Dataset

logger = logging.getLogger(__name__)


def evaluate_binary_accuracy(
    model,
    tokenizer,
    eval_ds: Dataset,
    max_new_tokens: int = 5,
) -> dict:
    """Evaluate binary Yes/No accuracy on recommendation task."""
    correct = 0
    total = 0

    for row in eval_ds:
        prompt = row["text"].rsplit("Answer:", 1)[0] + "Answer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated_ids = out[0, inputs.input_ids.shape[1]:]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True).strip().lower()

        expected = "yes" if row["label"] == 1 else "no"
        if generated.startswith(expected):
            correct += 1
        total += 1

    accuracy = correct / max(total, 1)
    logger.info(f"Binary accuracy: {correct}/{total} = {accuracy:.4f}")
    return {"eval/rec_accuracy": accuracy}


def evaluate_ranking(
    model,
    tokenizer,
    ranking_ds: Dataset,
    max_new_tokens: int = 5,
    k_values: list[int] = [1, 5],
) -> dict:
    """
    Evaluate ranking metrics (Hit@K, NDCG@10) on recommendation task.
    Each user has 1 positive + k_neg negative candidates.
    """
    user_scores = {}

    for row in ranking_ds:
        uid = row["user_id"]
        if uid not in user_scores:
            user_scores[uid] = []

        # Generate model's response
        prompt = (
            f'User has previously enjoyed: {row["history"]}.\n'
            f'Based on these preferences, would the user enjoy "{row["candidate"]}"?\n'
            f'Answer:'
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated_ids = out[0, inputs.input_ids.shape[1]:]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True).strip().lower()

        # Score: 1.0 if model says "yes", 0.0 otherwise
        score = 1.0 if generated.startswith("yes") else 0.0
        user_scores[uid].append((score, row["label"]))

    # Compute metrics per user
    hits = {k: 0 for k in k_values}
    ndcg_scores = []
    n_users = 0

    for uid, scored_items in user_scores.items():
        # Sort by model score (descending); no tie-breaking on labels
        ranked = sorted(scored_items, key=lambda x: -x[0])
        labels = [item[1] for item in ranked]

        for k in k_values:
            if 1 in labels[:k]:
                hits[k] += 1

        # NDCG@10
        ndcg = _compute_ndcg(labels, k=10)
        ndcg_scores.append(ndcg)
        n_users += 1

    metrics = {}
    for k in k_values:
        metrics[f"eval/hit_at_{k}"] = hits[k] / max(n_users, 1)
    metrics["eval/ndcg_at_10"] = sum(ndcg_scores) / max(len(ndcg_scores), 1)

    logger.info(f"Ranking metrics ({n_users} users): {metrics}")
    return metrics


def _compute_ndcg(labels: list[int], k: int = 10) -> float:
    """Compute NDCG@k for a single ranked list."""
    dcg = sum(
        label / math.log2(i + 2)
        for i, label in enumerate(labels[:k])
    )
    # Ideal DCG: all positives at top
    ideal_labels = sorted(labels, reverse=True)
    idcg = sum(
        label / math.log2(i + 2)
        for i, label in enumerate(ideal_labels[:k])
    )
    return dcg / max(idcg, 1e-10)
