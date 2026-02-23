"""Politeness evaluation using Intel Polite Guard scorer and ConvoKit strategies.

Two evaluation approaches:
1. Intel Polite Guard model scoring: classifies model outputs as Polite/Impolite
2. ConvoKit politeness strategies: counts specific politeness features in text
"""

import logging

import torch
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class PolitenessEvaluator:
    """Evaluate politeness of generated text using Intel Polite Guard."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._scorer = None
        self._scorer_tokenizer = None

    def _load_scorer(self):
        if self._scorer is None:
            model_id = "Intel/polite-guard"
            self._scorer_tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._scorer = AutoModelForSequenceClassification.from_pretrained(model_id)
            self._scorer.to(self.device)
            self._scorer.eval()

    def score_texts(self, texts: list[str], batch_size: int = 32) -> list[float]:
        """Score a list of texts for politeness. Returns probability of 'Polite' class."""
        self._load_scorer()

        scores = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self._scorer_tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            with torch.no_grad():
                logits = self._scorer(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
                # Assume class 1 = "Polite"
                polite_probs = probs[:, 1].cpu().tolist()
                scores.extend(polite_probs)

        return scores

    def evaluate_model_outputs(
        self,
        model,
        tokenizer,
        eval_prompts: list[str],
        max_new_tokens: int = 128,
    ) -> dict:
        """Generate responses and score them for politeness."""
        responses = []
        for prompt in eval_prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            response = tokenizer.decode(out[0], skip_special_tokens=True)
            responses.append(response)

        scores = self.score_texts(responses)

        return {
            "eval/politeness_score": sum(scores) / len(scores),
            "eval/politeness_scores": scores,
            "eval/num_polite": sum(1 for s in scores if s > 0.5),
            "eval/num_total": len(scores),
        }


def compute_convokit_strategies(texts: list[str]) -> dict[str, float]:
    """
    Compute ConvoKit politeness strategy features across texts.
    Returns mean counts of each strategy.
    """
    try:
        from convokit import TextParser
    except ImportError:
        logger.warning("convokit not installed, skipping strategy analysis")
        return {}

    # Politeness strategy keywords (simplified)
    strategies = {
        "gratitude": ["thank", "thanks", "grateful", "appreciate"],
        "deference": ["great", "nice", "good", "wonderful", "amazing"],
        "hedging": ["maybe", "perhaps", "possibly", "might", "could"],
        "apologizing": ["sorry", "apologize", "apologies", "excuse"],
        "please": ["please"],
        "indirect_request": ["would you", "could you", "might you", "would it be"],
    }

    strategy_counts = {s: 0 for s in strategies}
    for text in texts:
        text_lower = text.lower()
        for strategy, keywords in strategies.items():
            if any(kw in text_lower for kw in keywords):
                strategy_counts[strategy] += 1

    # Normalize by number of texts
    n = max(len(texts), 1)
    return {f"strategy/{k}": v / n for k, v in strategy_counts.items()}
