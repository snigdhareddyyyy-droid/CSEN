"""Datasets, returned as flat float tensors of shape (samples, n)."""

from dataclasses import dataclass

import torch

from csen.config import ExperimentConfig


@dataclass
class Splits:
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def support_mask(x: torch.Tensor) -> torch.Tensor:
    """1 where x is nonzero. Negative coefficients are part of the support too."""
    return (x != 0).to(torch.float32)


def synthetic_signals(count: int, n: int, k_range: tuple[int, int], seed: int) -> torch.Tensor:
    """Signals with a uniformly random support and N(0, 1) nonzero values."""
    generator = torch.Generator().manual_seed(seed)
    k = torch.randint(k_range[0], k_range[1] + 1, (count, 1), generator=generator)
    # Ranking random numbers gives each row a random permutation; keep the first k.
    rank = torch.rand(count, n, generator=generator).argsort(dim=1).argsort(dim=1)
    return torch.randn(count, n, generator=generator) * (rank < k)


def _load_mnist(data_dir: str, train: bool) -> torch.Tensor:
    from torchvision.datasets import MNIST

    images = MNIST(root=data_dir, train=train, download=True).data
    return images.flatten(1).float() / 255


def load_splits(config: ExperimentConfig, data_dir: str = "data") -> Splits:
    """Build disjoint train, validation and test sets."""
    if config.dataset == "synthetic":
        total = config.train_size + config.val_size + config.test_size
        x = synthetic_signals(total, config.n, config.k_range, config.seed + 1)
        return Splits(*x.split([config.train_size, config.val_size, config.test_size]))
    if config.dataset == "mnist":
        images = _load_mnist(data_dir, train=True)
        if config.train_size + config.val_size > len(images):
            raise ValueError("train_size + val_size exceeds MNIST's 60,000 training images")
        order = torch.randperm(len(images), generator=torch.Generator().manual_seed(config.seed + 1))
        train, val, _ = order.tensor_split([config.train_size, config.train_size + config.val_size])
        test = _load_mnist(data_dir, train=False)[: config.test_size]
        return Splits(images[train], images[val], test)
    raise ValueError(f"unknown dataset: {config.dataset!r}")
