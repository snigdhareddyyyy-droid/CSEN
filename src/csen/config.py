"""Experiment settings. Every run is fully described by one ExperimentConfig."""

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    side: int  # signals have n = side * side entries
    measurement_ratio: float = 0.25
    seed: int = 0

    # Dataset sizes (MNIST's test set is always the official 10,000 images)
    train_size: int = 50_000
    val_size: int = 5_000
    test_size: int = 2_000
    k_range: tuple[int, int] = (10, 30)  # synthetic sparsity, inclusive

    # Proxy: "lmmse" = (A'A + lam I)^-1 A'y, "adjoint" = A'y
    proxy: str = "lmmse"
    proxy_lam: float = 0.1

    # Optimisation
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    f1_weight: float = 1.0  # loss = MSE + f1_weight * soft-F1 loss
    train_snr_db: tuple[float, float] | None = None  # None trains without noise

    @property
    def n(self) -> int:
        return self.side**2

    @property
    def m(self) -> int:
        return int(self.measurement_ratio * self.n)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "ExperimentConfig":
        values = dict(values)
        for key in ("k_range", "train_snr_db"):
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        return cls(**values)


PRESETS = {
    "synthetic": ExperimentConfig(dataset="synthetic", side=16),
    "mnist": ExperimentConfig(dataset="mnist", side=28, train_size=55_000, test_size=10_000, epochs=10),
}


def get_config(dataset: str, **overrides) -> ExperimentConfig:
    """Return a preset, replacing only the overrides that are not None."""
    return replace(PRESETS[dataset], **{k: v for k, v in overrides.items() if v is not None})
