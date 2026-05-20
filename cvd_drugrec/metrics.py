from __future__ import annotations

from typing import Iterable


def set_metrics(pred: Iterable[str], truth: Iterable[str]) -> dict[str, float]:
    pred_set = set(pred)
    truth_set = set(truth)
    if not truth_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = pred_set | truth_set
    jaccard = tp / len(union) if union else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "jaccard": jaccard}


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def dose_accuracy(pred: Iterable[str], truth: Iterable[str]) -> float:
    pred_set = set(pred)
    truth_set = set(truth)
    if not truth_set:
        return 0.0
    return len(pred_set & truth_set) / len(truth_set)
