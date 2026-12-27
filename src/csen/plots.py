"""Figures drawn from evaluation results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"mse": "Mean squared error", "f1": "Support F1", "accuracy": "Support accuracy"}


def plot_metric(rows: list[dict], metric: str, title: str, path: Path) -> None:
    """One line per method over noise levels, with standard-error bars."""
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    figure, axis = plt.subplots(figsize=(9, 5))
    for method in dict.fromkeys(r["method"] for r in rows):
        points = [r for r in rows if r["method"] == method]
        axis.errorbar(
            [conditions.index(r["condition"]) for r in points],
            [r[metric] for r in points],
            yerr=[r[f"{metric}_sem"] for r in points],
            marker="o",
            capsize=3,
            label=method,
        )
    axis.set_xticks(range(len(conditions)), conditions)
    axis.set(xlabel="Measurement noise (SNR)", ylabel=LABELS[metric], title=title)
    if metric == "mse":
        axis.set_yscale("log")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
