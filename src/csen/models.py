"""Neural networks: two CSEN support estimators and the LISTA baseline."""

import torch
from torch import nn


class CSEN1(nn.Module):
    """Three convolutions mapping a proxy image to support probabilities."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden // 2, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, proxy: torch.Tensor) -> torch.Tensor:
        return self.net(proxy)


class CSEN2(nn.Module):
    """CSEN1 with one pool/upsample stage, which widens the receptive field."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        half = hidden // 2
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, half, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(half, half, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(half, half, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(half, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, proxy: torch.Tensor) -> torch.Tensor:
        return self.net(proxy)


def soft_threshold(z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    return z.sign() * (z.abs() - theta).clamp(min=0)


class LISTA(nn.Module):
    """ISTA unrolled for a fixed number of layers, with learned matrices.

    Weights start at their ISTA values, so before training the network computes
    exactly `layers` ISTA iterations from zero.
    """

    def __init__(self, A: torch.Tensor, layers: int = 4, lam: float = 0.1):
        super().__init__()
        A = A.detach().cpu()
        lipschitz = torch.linalg.matrix_norm(A, ord=2) ** 2
        self.S = nn.Parameter(A.T / lipschitz)
        W = torch.eye(A.shape[1]) - A.T @ A / lipschitz
        self.W = nn.ParameterList([nn.Parameter(W.clone()) for _ in range(layers - 1)])
        self.theta = nn.Parameter(torch.full((layers,), float(lam / lipschitz)))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        injected = y @ self.S.T
        theta = self.theta.clamp(min=0)
        z = soft_threshold(injected, theta[0])
        for W, layer_theta in zip(self.W, theta[1:]):
            z = soft_threshold(z @ W.T + injected, layer_theta)
        return z


MODEL_NAMES = ("csen1", "csen2", "lista")


def build_model(name: str, A: torch.Tensor) -> nn.Module:
    if name == "csen1":
        return CSEN1()
    if name == "csen2":
        return CSEN2()
    if name == "lista":
        return LISTA(A)
    raise ValueError(f"unknown model: {name!r}")
