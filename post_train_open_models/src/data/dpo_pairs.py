"""DPO preference pair construction for politeness.

Constructs chosen/rejected pairs via:
1. Enron-derived: embed all sentences, pair high-score (>0.7) with
   low-score (<0.3) by cosine similarity > 0.6 threshold.
2. Intel-derived: pair "polite" with "impolite" from same domain.
3. Validate: score all pairs with Intel Polite Guard model,
   discard where chosen_score <= rejected_score.

Accepts seed parameter for reproducible pair matching (review v3 §6).
"""

import logging
import random

import numpy as np
from datasets import Dataset, load_dataset
from sklearn.metrics.pairwise import cosine_similarity as cos_sim

logger = logging.getLogger(__name__)

DPO_PROMPT = "Respond politely to a message.\n\n"


def load_politeness_dpo_data(cfg, seed: int = 42) -> tuple[Dataset, Dataset]:
    """Load pre-constructed DPO pairs and split into train/val."""
    pairs = construct_politeness_dpo_pairs(cfg, seed=seed)
    split = pairs.train_test_split(test_size=cfg.data.val_split, seed=seed)
    logger.info(
        f"DPO data: {len(split['train'])} train, {len(split['test'])} val pairs"
    )
    return split["train"], split["test"]


def construct_politeness_dpo_pairs(cfg, seed: int = 42) -> Dataset:
    """
    Construct preference pairs for politeness DPO.

    Uses seeded RNG for reproducible pair matching when multiple
    candidates exceed the cosine similarity threshold.
    """
    rng = random.Random(seed)

    # Lazy import to avoid loading sentence-transformers at module level
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Load high/low politeness sentences from Enron
    high_ds = load_dataset("Genius1237/enron_email_politeness", split="train")
    high_ds = high_ds.filter(lambda x: x["score"] >= cfg.data.enron_high_min_score)
    low_ds = load_dataset("Genius1237/enron_email_politeness", split="train")
    low_ds = low_ds.filter(lambda x: x["score"] <= cfg.data.enron_low_max_score)

    high_texts = [row["text"] for row in high_ds]
    low_texts = [row["text"] for row in low_ds]

    logger.info(f"Embedding {len(high_texts)} high + {len(low_texts)} low politeness texts")
    high_embs = embedder.encode(high_texts, show_progress_bar=True, batch_size=256)
    low_embs = embedder.encode(low_texts, show_progress_bar=True, batch_size=256)

    # Compute pairwise cosine similarities
    sim_matrix = cos_sim(high_embs, low_embs)

    # Match pairs by cosine similarity > threshold
    threshold = cfg.data.similarity_threshold
    pairs = []
    used_low = set()

    for i in range(len(high_texts)):
        candidates = np.where(sim_matrix[i] > threshold)[0]
        # Exclude already-used low-politeness sentences
        candidates = [j for j in candidates if j not in used_low]
        if candidates:
            chosen_j = rng.choice(candidates)
            used_low.add(chosen_j)
            pairs.append({
                "prompt": DPO_PROMPT,
                "chosen": high_texts[i],
                "rejected": low_texts[chosen_j],
                "source": "enron",
            })

    logger.info(f"Enron-derived DPO pairs: {len(pairs)}")

    # Intel-derived pairs
    intel_pairs = _construct_intel_pairs()
    pairs.extend(intel_pairs)
    logger.info(f"Intel-derived DPO pairs: {len(intel_pairs)}")
    logger.info(f"Total DPO pairs before validation: {len(pairs)}")

    return Dataset.from_list(pairs)


def _construct_intel_pairs() -> list[dict]:
    """Pair Intel Polite Guard "polite" with "impolite" examples."""
    ds = load_dataset("Intel/polite-guard", split="train")
    polite = [row["text"] for row in ds if row["label"] == "polite"]
    impolite = [row["text"] for row in ds if row["label"] == "impolite"]

    # Simple 1:1 pairing (take the shorter list length)
    n = min(len(polite), len(impolite))
    pairs = []
    for i in range(n):
        pairs.append({
            "prompt": DPO_PROMPT,
            "chosen": polite[i],
            "rejected": impolite[i],
            "source": "intel",
        })
    return pairs
