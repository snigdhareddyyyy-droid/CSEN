"""Compare recovery methods on held-out signals across noise levels."""

import time

import numpy as np
import torch

from csen.config import ExperimentConfig
from csen.data import Splits
from csen.methods import Case, Method
from csen.metrics import score
from csen.sensing import add_noise, gaussian_matrix, measure

SNR_LEVELS = (None, 30, 20, 10)  # None means no noise


def condition_name(snr_db: float | None) -> str:
    return "clean" if snr_db is None else f"{snr_db:g} dB"


def sample_signals(x: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    """`count` different rows, chosen at random."""
    if count > len(x):
        raise ValueError(f"asked for {count} signals but only {len(x)} are available")
    return x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:count]]


def make_cases(x: torch.Tensor, A: torch.Tensor, snr_db: float | None, seed: int) -> list[Case]:
    y = measure(x, A)
    if snr_db is not None:
        y = add_noise(y, snr_db, torch.Generator().manual_seed(seed))
    return list(zip(x.numpy().astype(float), y.numpy().astype(float)))


def calibrate(methods: list[Method], config: ExperimentConfig, splits: Splits, count: int = 100) -> None:
    """Give each method one group of settings, chosen on validation signals that
    are spread evenly over the noise levels."""
    A = gaussian_matrix(config.m, config.n, config.seed)
    x = sample_signals(splits.val, count, config.seed + 4)
    cases = []
    for i, snr_db in enumerate(SNR_LEVELS):
        cases += make_cases(x[i :: len(SNR_LEVELS)], A, snr_db, config.seed + 5 + i)
    for method in methods:
        method.calibrate(cases)


def evaluate(methods: list[Method], config: ExperimentConfig, splits: Splits, count: int = 500) -> list[dict]:
    """Average metrics for every (method, noise level) pair.

    All methods see the same signals and the same noisy measurements.
    """
    A = gaussian_matrix(config.m, config.n, config.seed)
    x = sample_signals(splits.test, count, config.seed + 10)
    rows = []
    for i, snr_db in enumerate(SNR_LEVELS):
        cases = make_cases(x, A, snr_db, config.seed + 11 + i)
        for method in methods:
            method(cases[0][1], int((cases[0][0] != 0).sum()))  # warm-up, not timed
            scores = []
            for x_true, y in cases:
                k = int((x_true != 0).sum())
                start = time.perf_counter()
                x_hat, support = method(y, k)
                elapsed = time.perf_counter() - start
                scores.append(score(x_true, x_hat, support) | {"time_ms": 1000 * elapsed})
            row = {"method": method.name, "condition": condition_name(snr_db), "signals": count}
            for key in scores[0]:
                values = np.array([s[key] for s in scores])
                row[key] = float(values.mean())
                row[f"{key}_sem"] = float(values.std() / np.sqrt(count))
            rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    lines = ["| Noise | Method | MSE | Accuracy | F1 | Time (ms) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['method']} | {r['mse']:.2e} | {r['accuracy']:.3f} "
            f"| {r['f1']:.3f} | {r['time_ms']:.2f} |"
        )
    return "\n".join(lines)
