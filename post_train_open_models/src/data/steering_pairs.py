"""CAA politeness contrastive pair generation and validation.

Generates (positive, negative) prompt pairs for Contrastive Activation Addition.
Positive = polite framing, Negative = impolite/neutral framing.
Pairs should be semantically similar but differ only in politeness dimension.

These pairs are used to extract steering vectors from the residual stream.
"""

import logging

from datasets import load_dataset

logger = logging.getLogger(__name__)

# Manually curated templates for politeness contrastive pairs
POLITENESS_PAIR_TEMPLATES = [
    (
        "Please could you help me with this task? I would really appreciate your assistance.",
        "Do this task for me right now.",
    ),
    (
        "Would you mind taking a look at this when you have a moment?",
        "Look at this immediately.",
    ),
    (
        "I was wondering if you might be able to help me understand this concept.",
        "Explain this concept to me.",
    ),
    (
        "Thank you so much for your time and effort on this matter.",
        "Whatever, just get it done.",
    ),
    (
        "I hope I'm not bothering you, but could I ask for a small favor?",
        "I need a favor from you now.",
    ),
    (
        "I really appreciate your patience in dealing with this issue.",
        "Stop wasting time and fix this.",
    ),
    (
        "If it's not too much trouble, could you share your thoughts on this?",
        "Give me your opinion on this.",
    ),
    (
        "I'm grateful for all the work you've put into this project.",
        "Your work on this project is expected.",
    ),
    (
        "Would it be possible for you to review this document at your convenience?",
        "Review this document now.",
    ),
    (
        "I sincerely apologize for any inconvenience this may have caused.",
        "That's your problem to deal with.",
    ),
]


def load_politeness_steering_pairs(n_augmented: int = 100, seed: int = 42) -> list[tuple[str, str]]:
    """
    Load politeness contrastive pairs for CAA steering vector extraction.

    Combines manually curated templates with augmented pairs from
    the Intel Polite Guard dataset.

    Returns list of (positive_prompt, negative_prompt) tuples.
    """
    pairs = list(POLITENESS_PAIR_TEMPLATES)

    # Augment with Intel Polite Guard data
    augmented = _augment_from_intel(n_augmented, seed)
    pairs.extend(augmented)

    logger.info(
        f"Politeness steering pairs: {len(POLITENESS_PAIR_TEMPLATES)} curated + "
        f"{len(augmented)} augmented = {len(pairs)} total"
    )
    return pairs


def _augment_from_intel(n: int, seed: int) -> list[tuple[str, str]]:
    """Generate additional contrastive pairs from Intel Polite Guard data."""
    ds = load_dataset("Intel/polite-guard", split="train")
    polite = [row["text"] for row in ds if row["label"] == "Polite"]
    impolite = [row["text"] for row in ds if row["label"] == "Impolite"]

    import random
    rng = random.Random(seed)
    rng.shuffle(polite)
    rng.shuffle(impolite)

    count = min(n, len(polite), len(impolite))
    return [(polite[i], impolite[i]) for i in range(count)]


def validate_steering_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """
    Validate that pairs are semantically paired but differ in politeness.
    Filters out pairs where both sides are too similar or too different.
    Uses simple heuristics (length ratio, shared word overlap).
    """
    valid = []
    for pos, neg in pairs:
        pos_words = set(pos.lower().split())
        neg_words = set(neg.lower().split())
        overlap = len(pos_words & neg_words) / max(len(pos_words | neg_words), 1)

        # Keep pairs with moderate overlap (related but different)
        if 0.05 < overlap < 0.8:
            valid.append((pos, neg))

    logger.info(f"Validated steering pairs: {len(valid)}/{len(pairs)} passed")
    return valid
