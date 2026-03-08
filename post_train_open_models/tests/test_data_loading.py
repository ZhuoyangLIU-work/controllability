"""Tests for data loading and preprocessing."""

from unittest.mock import patch

import pytest
from datasets import Dataset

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


# --- Intel Polite Guard label tests ---

MOCK_INTEL_DATA = Dataset.from_list([
    {"text": "Thank you so much!", "label": "polite"},
    {"text": "That's nice of you.", "label": "somewhat polite"},
    {"text": "Whatever.", "label": "neutral"},
    {"text": "Do it now.", "label": "impolite"},
    {"text": "I appreciate your help.", "label": "polite"},
    {"text": "Get out.", "label": "impolite"},
])


@patch("src.data.politeness.load_dataset", return_value=MOCK_INTEL_DATA)
def test_load_intel_polite_guard_filters_labels(mock_load):
    """load_intel_polite_guard should filter by lowercase labels."""
    from src.data.politeness import load_intel_polite_guard

    ds = load_intel_polite_guard(labels=["polite", "somewhat polite"])
    assert len(ds) == 3  # 2 polite + 1 somewhat polite


@patch("src.data.politeness.load_dataset", return_value=MOCK_INTEL_DATA)
def test_load_intel_polite_guard_no_echo(mock_load):
    """SFT text should not repeat the same sentence as both prompt and response."""
    from src.data.politeness import load_intel_polite_guard

    ds = load_intel_polite_guard(labels=["polite"])
    for row in ds:
        text = row["text"]
        # The text should have a prompt part and a response part
        parts = text.split("\n\n", 1)
        assert len(parts) == 2, f"Expected prompt + response separated by \\n\\n, got: {text}"
        prompt_part = parts[0]
        response_part = parts[1]
        # Response should not be identical to something in the prompt
        assert response_part not in prompt_part, (
            f"Response echoes the prompt: {text}"
        )


# --- DPO pair tests ---

@patch("src.data.dpo_pairs.load_dataset", return_value=MOCK_INTEL_DATA)
def test_construct_intel_pairs_lowercase_labels(mock_load):
    """_construct_intel_pairs should use lowercase labels."""
    from src.data.dpo_pairs import _construct_intel_pairs

    pairs = _construct_intel_pairs()
    assert len(pairs) == 2  # 2 polite, 2 impolite -> 2 pairs
    for pair in pairs:
        assert "prompt" in pair, "DPO pair missing 'prompt' field"
        assert "chosen" in pair, "DPO pair missing 'chosen' field"
        assert "rejected" in pair, "DPO pair missing 'rejected' field"
        assert len(pair["prompt"]) > 0, "DPO pair has empty prompt"


# --- Steering pair tests ---

@patch("src.data.steering_pairs.load_dataset", return_value=MOCK_INTEL_DATA)
def test_augment_from_intel_lowercase_labels(mock_load):
    """_augment_from_intel should use lowercase labels."""
    from src.data.steering_pairs import _augment_from_intel

    pairs = _augment_from_intel(n=10, seed=42)
    assert len(pairs) == 2  # 2 polite, 2 impolite -> min(10, 2, 2) = 2
    for pos, neg in pairs:
        assert isinstance(pos, str)
        assert isinstance(neg, str)
