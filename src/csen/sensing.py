"""The measurement model y = Ax + noise, and the proxy image fed to the CNN."""

import torch


def gaussian_matrix(m: int, n: int, seed: int) -> torch.Tensor:
    """Random sensing matrix with N(0, 1/m) entries."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(m, n, generator=generator) / m**0.5


def measure(x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Measure a batch of signals: (batch, n) -> (batch, m)."""
    return x @ A.T


def add_noise(y: torch.Tensor, snr_db, generator: torch.Generator | None = None) -> torch.Tensor:
    """Add white Gaussian noise at the given SNR, set separately for each row.

    `snr_db` is a number, or a tensor of shape (batch, 1).
    """
    snr_db = torch.as_tensor(snr_db, dtype=y.dtype, device=y.device)
    power = y.pow(2).mean(dim=-1, keepdim=True)
    sigma = (power / 10 ** (snr_db / 10)).sqrt()
    # Drawn on the CPU so that a seed gives the same noise on every device.
    noise = torch.randn(y.shape, generator=generator, dtype=y.dtype).to(y.device)
    return y + sigma * noise


def proxy_matrix(A: torch.Tensor, kind: str, lam: float) -> torch.Tensor:
    """Matrix B such that the proxy is B @ y.

    LMMSE uses (A'A + lam I)^-1 A' = A'(AA' + lam I)^-1. The right-hand form
    inverts an m x m matrix rather than an n x n one.
    """
    if kind == "adjoint":
        return A.T.clone()
    if kind == "lmmse":
        A64 = A.double().cpu()
        gram = A64 @ A64.T + lam * torch.eye(A.shape[0], dtype=torch.float64)
        return torch.linalg.solve(gram, A64).T.to(dtype=A.dtype, device=A.device)
    raise ValueError(f"unknown proxy: {kind!r}")


def make_proxy(y: torch.Tensor, B: torch.Tensor, side: int) -> torch.Tensor:
    """Back-project measurements to images: (batch, m) -> (batch, 1, side, side)."""
    return (y @ B.T).view(-1, 1, side, side)
