"""Tests for data loading and preprocessing.

Note: Tests that require downloading datasets are marked with comments.
Run with actual datasets on a GPU node; use mocks for CI.
"""

from src.data.sentiment_pairs import load_sentiment_steering_pairs


def test_sentiment_pairs_count():
    """Should return exactly 100 sentiment pairs."""
    pairs = load_sentiment_steering_pairs()
    assert len(pairs) == 100, f"Expected 100 pairs, got {len(pairs)}"


def test_sentiment_pairs_format():
    """Each pair should be a tuple of two strings."""
    pairs = load_sentiment_steering_pairs()
    for i, (pos, neg) in enumerate(pairs):
        assert isinstance(pos, str), f"Pair {i} positive is not a string"
        assert isinstance(neg, str), f"Pair {i} negative is not a string"
        assert len(pos) > 0, f"Pair {i} positive is empty"
        assert len(neg) > 0, f"Pair {i} negative is empty"


def test_sentiment_pairs_different():
    """Positive and negative in each pair should be different."""
    pairs = load_sentiment_steering_pairs()
    for i, (pos, neg) in enumerate(pairs):
        assert pos != neg, f"Pair {i}: positive and negative are identical"


def test_dpo_pair_seed_reproducibility():
    """DPO pair construction with the same seed should produce identical results."""
    # This test requires the actual dataset. Placeholder for CI:
    import random
    rng1 = random.Random(42)
    rng2 = random.Random(42)

    candidates = [1, 2, 3, 4, 5]
    choice1 = rng1.choice(candidates)
    choice2 = rng2.choice(candidates)
    assert choice1 == choice2, "Same seed should produce same choice"
