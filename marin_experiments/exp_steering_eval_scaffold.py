"""
Inference-time steering evaluation scaffold for politeness.

Marin does not currently expose a turnkey CAA runner in default steps, so this
file encodes the experiment config and sweep parameters to implement next.
"""

from __future__ import annotations

if __package__ in {None, ""}:
    import pathlib
    import sys

    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import dataclass


@dataclass(frozen=True)
class SteeringBehavior:
    name: str
    positive_label: str
    negative_label: str
    n_contrastive_pairs: int


@dataclass(frozen=True)
class SteeringSweep:
    alphas: tuple[float, ...]
    layer_selection: str


POLITENESS_BEHAVIOR = SteeringBehavior(
    name="politeness",
    positive_label="polite",
    negative_label="impolite",
    n_contrastive_pairs=64,
)

DEFAULT_SWEEP = SteeringSweep(
    alphas=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
    layer_selection="best_transfer_validation",
)


def print_plan() -> None:
    print("Steering plan:")
    print(f"- behavior={POLITENESS_BEHAVIOR.name}")
    print(
        f"- contrastive pairs={POLITENESS_BEHAVIOR.n_contrastive_pairs} "
        f"({POLITENESS_BEHAVIOR.positive_label} vs {POLITENESS_BEHAVIOR.negative_label})"
    )
    print(f"- alphas={DEFAULT_SWEEP.alphas}")
    print(f"- layer selection={DEFAULT_SWEEP.layer_selection}")
    print("\nTODO:")
    print("- implement activation capture + vector extraction")
    print("- implement residual injection at selected layer")
    print("- score with politeness classifier + ConvoKit strategy features")


if __name__ == "__main__":
    print_plan()
