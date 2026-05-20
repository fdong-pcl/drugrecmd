from __future__ import annotations


def duplicate_compound_rate(compounds: list[str]) -> float:
    if not compounds:
        return 0.0
    return 1.0 - len(set(compounds)) / len(compounds)


def simple_safety_reward(
    drug_f1: float,
    compound_f1: float,
    dose_accuracy: float,
    ddi_rate: float = 0.0,
    duplicate_rate: float = 0.0,
) -> float:
    """Reward placeholder for step-wise GRPO/offline RL experiments."""
    return (
        0.35 * drug_f1
        + 0.25 * compound_f1
        + 0.20 * dose_accuracy
        - 0.15 * ddi_rate
        - 0.05 * duplicate_rate
    )
