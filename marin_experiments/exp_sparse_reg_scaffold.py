"""
Sparse-regularization experiment scaffold.

This file captures sparse-reg sweep configs from the design doc, but does not
inject the regularization into Marin's loss yet. Use it as the implementation
entry point for a custom train step.
"""

from __future__ import annotations

if __package__ in {None, ""}:
    import pathlib
    import sys

    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

from marin_experiments.common import dense_150m_cfg, dense_300m_cfg


@dataclass(frozen=True)
class SparseRegPenalty:
    lambda_nn: float
    apply_every_k_steps: int
    layer_stride: int


@dataclass(frozen=True)
class SparseRegRun:
    name: str
    base_model: str
    model_cfg: object
    penalty: SparseRegPenalty


SPARSE_REG_SWEEP = (
    SparseRegPenalty(lambda_nn=1e-4, apply_every_k_steps=8, layer_stride=4),
    SparseRegPenalty(lambda_nn=3e-4, apply_every_k_steps=8, layer_stride=4),
    SparseRegPenalty(lambda_nn=1e-3, apply_every_k_steps=16, layer_stride=4),
)


def planned_runs() -> list[SparseRegRun]:
    runs: list[SparseRegRun] = []
    for penalty in SPARSE_REG_SWEEP:
        runs.append(
            SparseRegRun(
                name=f"sparse_reg_150m_l{penalty.lambda_nn:g}_k{penalty.apply_every_k_steps}",
                base_model="dense_150m",
                model_cfg=dense_150m_cfg(),
                penalty=penalty,
            )
        )
        runs.append(
            SparseRegRun(
                name=f"sparse_reg_300m_l{penalty.lambda_nn:g}_k{penalty.apply_every_k_steps}",
                base_model="dense_300m",
                model_cfg=dense_300m_cfg(),
                penalty=penalty,
            )
        )
    return runs


def not_implemented_yet() -> None:
    raise NotImplementedError(
        "Sparse-reg is intentionally scaffolded only. "
        "To make this runnable, patch Marin training to add: "
        "L_total = L_lm + lambda_nn * R_nn and schedule R_nn every k steps."
    )


if __name__ == "__main__":
    print("Planned sparse-reg runs:")
    for run in planned_runs():
        print(
            f"- {run.name}: base={run.base_model}, lambda={run.penalty.lambda_nn}, "
            f"every_k={run.penalty.apply_every_k_steps}, layer_stride={run.penalty.layer_stride}"
        )
    print("\nNo training is launched from this scaffold.")
