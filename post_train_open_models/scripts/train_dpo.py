"""Phase 4 entry point: DPO training via Hydra."""

from src.training.dpo import train_dpo

if __name__ == "__main__":
    train_dpo()
