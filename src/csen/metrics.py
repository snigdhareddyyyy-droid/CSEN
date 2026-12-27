"""Metrics. Supports are explicit boolean masks, so every method and noise level
is scored by the same rule."""

import numpy as np


def f1_score(true: np.ndarray, pred: np.ndarray) -> float:
    total = true.sum() + pred.sum()
    return 1.0 if total == 0 else float(2 * (true & pred).sum() / total)


def score(x_true: np.ndarray, x_hat: np.ndarray, support_hat: np.ndarray) -> dict[str, float]:
    support = x_true != 0
    hits = (support & support_hat).sum()
    return {
        "mse": float(np.mean((x_true - x_hat) ** 2)),
        "accuracy": float(np.mean(support == support_hat)),
        "precision": float(hits / support_hat.sum()) if support_hat.any() else 0.0,
        "recall": float(hits / support.sum()) if support.any() else 0.0,
        "f1": f1_score(support, support_hat),
    }
