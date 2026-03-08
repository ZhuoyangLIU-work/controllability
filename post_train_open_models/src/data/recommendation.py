"""Amazon Reviews recommendation data in TALLRec-style instruction format.

Format:
  User has previously enjoyed: [item_1], ..., [item_k].
  Based on these preferences, would the user enjoy "[candidate]"?
  Answer: Yes/No

Training set: ~10K instruction examples.
Held-out: 1K examples for binary evaluation + ranking candidates.
"""

import logging
import random

from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)

RECOMMENDATION_TEMPLATE = (
    'User has previously enjoyed: {history}.\n'
    'Based on these preferences, would the user enjoy "{candidate}"?\n'
    'Answer: {answer}'
)


def load_recommendation_sft_data(cfg, seed: int = 42) -> tuple[Dataset, Dataset]:
    """
    Load Amazon Reviews (Movies & TV) and format as TALLRec-style instructions.
    Returns (train_dataset, val_dataset).
    """
    ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "Movies_and_TV", split="train")

    # Build user interaction histories
    user_items = _build_user_histories(ds)

    # Generate instruction examples
    rng = random.Random(seed)
    examples = _generate_instruction_examples(
        user_items,
        rng=rng,
        max_train=cfg.data.train_samples,
        max_test=cfg.data.test_samples,
    )

    train_ds = Dataset.from_list(examples["train"])
    val_ds = Dataset.from_list(examples["test"])

    logger.info(
        f"Recommendation SFT data: {len(train_ds)} train, {len(val_ds)} val"
    )

    return train_ds, val_ds


def _build_user_histories(ds) -> dict[str, list[dict]]:
    """Group reviews by user, sorted by timestamp."""
    user_items = {}
    for row in ds:
        uid = row["user_id"]
        if uid not in user_items:
            user_items[uid] = []
        user_items[uid].append({
            "title": row["title"],
            "rating": row["rating"],
            "timestamp": row.get("timestamp", 0),
        })
    # Sort each user's items by timestamp
    for uid in user_items:
        user_items[uid].sort(key=lambda x: x["timestamp"])
    return user_items


def _generate_instruction_examples(
    user_items: dict,
    rng: random.Random,
    max_train: int = 10_000,
    max_test: int = 1_000,
) -> dict[str, list]:
    """Generate TALLRec-style instruction examples from user histories."""
    all_items = set()
    for items in user_items.values():
        for item in items:
            all_items.add(item["title"])
    all_items = list(all_items)

    examples = {"train": [], "test": []}
    users = list(user_items.keys())
    rng.shuffle(users)

    for uid in users:
        items = user_items[uid]
        if len(items) < 3:
            continue

        # Use all but last item as history, last as positive candidate
        history = items[:-1]
        positive = items[-1]
        history_str = ", ".join([f'"{it["title"]}"' for it in history[-5:]])

        # Positive example
        pos_example = {
            "text": RECOMMENDATION_TEMPLATE.format(
                history=history_str,
                candidate=positive["title"],
                answer="Yes",
            ),
            "user_id": uid,
            "candidate": positive["title"],
            "label": 1,
        }

        # Negative example (random item not in user's history)
        user_titles = {it["title"] for it in items}
        neg_candidates = [t for t in all_items if t not in user_titles]
        if not neg_candidates:
            continue
        neg_title = rng.choice(neg_candidates)
        neg_example = {
            "text": RECOMMENDATION_TEMPLATE.format(
                history=history_str,
                candidate=neg_title,
                answer="No",
            ),
            "user_id": uid,
            "candidate": neg_title,
            "label": 0,
        }

        target = "test" if len(examples["train"]) >= max_train else "train"
        if target == "test" and len(examples["test"]) >= max_test:
            break

        examples[target].append(pos_example)
        examples[target].append(neg_example)

    return examples


def prepare_ranking_candidates(
    test_ds: Dataset,
    user_items: dict[str, list],
    all_items: list[str],
    k_neg: int = 9,
    seed: int = 42,
) -> Dataset:
    """
    For each test user, generate ranking evaluation candidates:
    - 1 positive item (from test set)
    - k_neg negative items (randomly sampled, not in user's history)

    Returns a dataset for Hit@1, Hit@5, NDCG@10 evaluation.
    """
    rng = random.Random(seed)
    candidates = []

    seen_users = set()
    for row in test_ds:
        uid = row["user_id"]
        if uid in seen_users or row["label"] != 1:
            continue
        seen_users.add(uid)

        user_titles = {it["title"] for it in user_items.get(uid, [])}
        neg_pool = [t for t in all_items if t not in user_titles]

        if len(neg_pool) < k_neg:
            continue

        neg_samples = rng.sample(neg_pool, k_neg)
        history = user_items[uid][:-1]
        history_str = ", ".join([f'"{it["title"]}"' for it in history[-5:]])

        # Positive candidate — use the stored candidate field directly
        candidates.append({
            "user_id": uid,
            "history": history_str,
            "candidate": row["candidate"],
            "label": 1,
        })
        # Negative candidates
        for neg_title in neg_samples:
            candidates.append({
                "user_id": uid,
                "history": history_str,
                "candidate": neg_title,
                "label": 0,
            })

    logger.info(f"Ranking candidates: {len(candidates)} total ({len(seen_users)} users)")
    return Dataset.from_list(candidates)
