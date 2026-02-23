"""Phase 0: Download, preprocess, and validate all datasets.

Prepares:
1. Politeness SFT data (Enron + Intel Polite Guard)
2. Recommendation SFT data (Amazon Reviews Movies & TV)
3. DPO preference pairs (embedding-matched, seeded)
4. CAA steering pairs (politeness + sentiment)
5. Ranking evaluation candidates
"""

import json
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def prepare_all(seed: int = 42):
    os.makedirs(DATA_DIR, exist_ok=True)

    stats = {}

    # 1. Politeness SFT data
    logger.info("=" * 60)
    logger.info("Preparing politeness SFT data...")
    from src.data.politeness import load_enron_high_politeness, load_intel_polite_guard

    enron = load_enron_high_politeness(min_score=0.7, max_samples=10_000, seed=seed)
    intel_polite = load_intel_polite_guard(label="Polite")
    stats["enron_high_politeness"] = len(enron)
    stats["intel_polite_guard"] = len(intel_polite)

    # Save preprocessed
    enron.save_to_disk(os.path.join(DATA_DIR, "enron_high_politeness"))
    intel_polite.save_to_disk(os.path.join(DATA_DIR, "intel_polite_guard"))

    # 2. DPO pairs
    logger.info("=" * 60)
    logger.info("Constructing DPO preference pairs...")
    from omegaconf import OmegaConf
    dpo_cfg = OmegaConf.create({
        "data": {
            "enron_high_min_score": 0.7,
            "enron_low_max_score": 0.3,
            "similarity_threshold": 0.6,
            "val_split": 0.1,
        },
        "seed": seed,
    })
    from src.data.dpo_pairs import construct_politeness_dpo_pairs
    dpo_pairs = construct_politeness_dpo_pairs(dpo_cfg, seed=seed)
    stats["dpo_pairs"] = len(dpo_pairs)
    dpo_pairs.save_to_disk(os.path.join(DATA_DIR, "dpo_politeness_pairs"))

    # 3. Steering pairs
    logger.info("=" * 60)
    logger.info("Loading steering pairs...")
    from src.data.steering_pairs import load_politeness_steering_pairs, validate_steering_pairs
    politeness_pairs = load_politeness_steering_pairs(n_augmented=100, seed=seed)
    validated_pairs = validate_steering_pairs(politeness_pairs)
    stats["politeness_steering_pairs"] = len(politeness_pairs)
    stats["politeness_steering_pairs_validated"] = len(validated_pairs)

    from src.data.sentiment_pairs import load_sentiment_steering_pairs
    sentiment_pairs = load_sentiment_steering_pairs()
    stats["sentiment_steering_pairs"] = len(sentiment_pairs)

    # Save steering pairs as JSON
    with open(os.path.join(DATA_DIR, "politeness_steering_pairs.json"), "w") as f:
        json.dump(validated_pairs, f, indent=2)
    with open(os.path.join(DATA_DIR, "sentiment_steering_pairs.json"), "w") as f:
        json.dump(sentiment_pairs, f, indent=2)

    # 4. Summary
    logger.info("=" * 60)
    logger.info("Data preparation summary:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")

    with open(os.path.join(DATA_DIR, "data_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"All data saved to {DATA_DIR}/")


if __name__ == "__main__":
    prepare_all(seed=42)
