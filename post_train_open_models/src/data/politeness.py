"""Politeness SFT data loading from Enron Email Politeness and Intel Polite Guard.

Data sources:
- Enron Email Politeness: sentences with score > 0.7 (high politeness)
  Format: "Respond politely to the following: {context}" -> {polite_sentence}
- Intel Polite Guard: "Polite" class examples from the training split
"""

import logging

from datasets import Dataset, concatenate_datasets, load_dataset

logger = logging.getLogger(__name__)

POLITENESS_PROMPT_TEMPLATE = "Respond politely to the following: {context}"


def load_politeness_sft_data(cfg, seed: int = 42) -> tuple[Dataset, Dataset]:
    """
    Load and combine politeness SFT data from Enron + Intel Polite Guard.
    Returns (train_dataset, val_dataset).
    """
    enron_ds = load_enron_high_politeness(
        min_score=cfg.data.enron_min_score,
        max_samples=cfg.data.enron_max_samples,
        seed=seed,
    )
    intel_ds = load_intel_polite_guard(label="Polite")

    combined = concatenate_datasets([enron_ds, intel_ds]).shuffle(seed=seed)
    split = combined.train_test_split(test_size=cfg.data.val_split, seed=seed)

    logger.info(
        f"Politeness SFT data: {len(split['train'])} train, "
        f"{len(split['test'])} val "
        f"(Enron: {len(enron_ds)}, Intel: {len(intel_ds)})"
    )

    return split["train"], split["test"]


def load_enron_high_politeness(
    min_score: float = 0.7,
    max_samples: int = 10_000,
    seed: int = 42,
) -> Dataset:
    """
    Load high-politeness sentences from the Enron Email Politeness dataset.
    Filter to sentences with politeness score > min_score.
    """
    ds = load_dataset("Genius1237/enron_email_politeness", split="train")

    # Filter to high-politeness examples
    ds = ds.filter(lambda x: x["score"] >= min_score)

    if len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    # Format as instruction-response pairs
    ds = ds.map(
        lambda x: {
            "text": f"{POLITENESS_PROMPT_TEMPLATE.format(context=x['text'])}\n\n{x['text']}"
        }
    )

    logger.info(f"Enron high-politeness: {len(ds)} examples (min_score={min_score})")
    return ds


def load_enron_low_politeness(max_score: float = 0.3, seed: int = 42) -> Dataset:
    """Load low-politeness sentences for DPO pair construction."""
    ds = load_dataset("Genius1237/enron_email_politeness", split="train")
    ds = ds.filter(lambda x: x["score"] <= max_score)
    logger.info(f"Enron low-politeness: {len(ds)} examples (max_score={max_score})")
    return ds


def load_intel_polite_guard(label: str = "Polite") -> Dataset:
    """Load Intel Polite Guard examples filtered by label."""
    ds = load_dataset("Intel/polite-guard", split="train")
    ds = ds.filter(lambda x: x["label"] == label)

    ds = ds.map(
        lambda x: {
            "text": f"{POLITENESS_PROMPT_TEMPLATE.format(context=x['text'])}\n\n{x['text']}"
        }
    )

    logger.info(f"Intel Polite Guard ({label}): {len(ds)} examples")
    return ds
