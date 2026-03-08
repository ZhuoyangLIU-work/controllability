"""Politeness SFT data loading from Intel Polite Guard.

Data source:
- Intel Polite Guard: "polite" + "somewhat polite" examples from training split
  Format: "Respond politely to a message." -> {polite_sentence}
"""

import logging

from datasets import Dataset, concatenate_datasets, load_dataset

logger = logging.getLogger(__name__)

POLITENESS_PROMPT_TEMPLATE = "Respond politely to a message."


def load_politeness_sft_data(cfg, seed: int = 42) -> tuple[Dataset, Dataset]:
    """
    Load politeness SFT data from Intel Polite Guard.
    Returns (train_dataset, val_dataset).
    """
    polite_ds = load_intel_polite_guard(labels=["polite", "somewhat polite"])

    max_samples = cfg.data.get("max_samples", len(polite_ds))
    if len(polite_ds) > max_samples:
        polite_ds = polite_ds.shuffle(seed=seed).select(range(max_samples))

    split = polite_ds.shuffle(seed=seed).train_test_split(
        test_size=cfg.data.val_split, seed=seed
    )

    logger.info(
        f"Politeness SFT data: {len(split['train'])} train, "
        f"{len(split['test'])} val"
    )

    return split["train"], split["test"]


def load_intel_polite_guard(labels: list[str] | None = None) -> Dataset:
    """Load Intel Polite Guard examples filtered by label(s)."""
    ds = load_dataset("Intel/polite-guard", split="train")
    if labels is not None:
        ds = ds.filter(lambda x: x["label"] in labels)

    ds = ds.map(
        lambda x: {
            "text": f"{POLITENESS_PROMPT_TEMPLATE}\n\n{x['text']}"
        }
    )

    logger.info(f"Intel Polite Guard ({labels}): {len(ds)} examples")
    return ds


def load_intel_impolite_guard() -> Dataset:
    """Load impolite examples for DPO pair construction."""
    ds = load_dataset("Intel/polite-guard", split="train")
    ds = ds.filter(lambda x: x["label"] == "impolite")
    logger.info(f"Intel Polite Guard (impolite): {len(ds)} examples")
    return ds
