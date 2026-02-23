"""Phase 1-3 entry point: SFT training via Hydra."""

from src.training.sft import train_sft

if __name__ == "__main__":
    train_sft()
