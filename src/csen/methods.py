"""The recovery methods behind one interface.

Each method maps (y, k) to (estimate, support mask). Settings such as thresholds
are chosen by `calibrate` on validation data, never on the test set.
"""

import numpy as np
import torch
from torch import nn

from csen.metrics import f1_score
from csen.sensing import make_proxy
from csen.solvers import ista, least_squares, omp, prior_weights, ridge_least_squares

Case = tuple[np.ndarray, np.ndarray]  # (true signal, measurements)

LAMBDAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
RIDGES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
TOLERANCES = (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.3)
TAUS = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2).tolist())


def _best_cutoff(truths: list, scores: list, cutoffs: tuple) -> float:
    """Cutoff on `scores` giving the highest mean support F1."""
    return max(cutoffs, key=lambda c: np.mean([f1_score(x != 0, s > c) for x, s in zip(truths, scores)]))


class Method:
    name: str

    def calibrate(self, cases: list[Case]) -> None:
        """Choose settings on validation cases. Default: nothing to choose."""

    def settings(self) -> dict[str, float]:
        return {}

    def __call__(self, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class OracleOMP(Method):
    """OMP told the true sparsity k, which favours it: no other method sees k."""

    name = "OMP (oracle k)"

    def __init__(self, A: np.ndarray):
        self.A = A

    def __call__(self, y, k):
        return omp(self.A, y, k)


class ISTAMethod(Method):
    name = "ISTA"

    def __init__(self, A: np.ndarray, lam: float = 0.01, tol: float = 1e-3):
        self.A, self.lam, self.tol = A, lam, tol
        self.lipschitz = float(np.linalg.norm(A, ord=2) ** 2)

    def solve(self, y: np.ndarray, lam: float, weights: np.ndarray | None) -> np.ndarray:
        return ista(self.A, y, lam, weights, lipschitz=self.lipschitz)

    def weights(self, y: np.ndarray) -> np.ndarray | None:
        return None

    def calibrate(self, cases):
        """Pick lambda by reconstruction error, then the support cutoff by F1."""
        truths = [x for x, _ in cases]
        weights = [self.weights(y) for _, y in cases]
        best_error = np.inf
        for lam in LAMBDAS:
            estimates = [self.solve(y, lam, w) for (_, y), w in zip(cases, weights)]
            error = np.mean([np.mean((x - e) ** 2) for x, e in zip(truths, estimates)])
            if error < best_error:
                best_error, self.lam, best = error, lam, estimates
        self.tol = _best_cutoff(truths, [np.abs(e) for e in best], TOLERANCES)

    def settings(self):
        return {"lam": self.lam, "tol": self.tol}

    def __call__(self, y, k):
        x = self.solve(y, self.lam, self.weights(y))
        return x, np.abs(x) > self.tol


class SupportEstimator:
    """A trained CSEN wrapped as y -> support probabilities."""

    def __init__(self, model: nn.Module, B: torch.Tensor, side: int):
        self.model, self.B, self.side = model.cpu().eval(), B.cpu(), side

    @torch.no_grad()
    def __call__(self, y: np.ndarray) -> np.ndarray:
        proxy = make_proxy(torch.as_tensor(y, dtype=torch.float32)[None], self.B, self.side)
        return self.model(proxy).flatten().numpy().astype(float)


class CSENLeastSquares(Method):
    def __init__(self, name: str, A: np.ndarray, estimator: SupportEstimator, tau: float = 0.5):
        self.name, self.A, self.estimator, self.tau = f"{name} + LS", A, estimator, tau

    def calibrate(self, cases):
        self.tau = _best_cutoff([x for x, _ in cases], [self.estimator(y) for _, y in cases], TAUS)

    def settings(self):
        return {"tau": self.tau}

    def __call__(self, y, k):
        support = self.estimator(y) > self.tau
        return least_squares(self.A, y, support), support


class CSENRidge(CSENLeastSquares):
    """CSEN + LS with a ridge penalty. The predicted support is the same."""

    def __init__(self, name: str, A: np.ndarray, estimator: SupportEstimator, tau: float = 0.5, ridge: float = 0.1):
        super().__init__(name, A, estimator, tau)
        self.name, self.ridge = f"{name} + ridge LS", ridge

    def calibrate(self, cases):
        """Pick tau by support F1, then the ridge by reconstruction error."""
        super().calibrate(cases)
        supports = [self.estimator(y) > self.tau for _, y in cases]

        def error(ridge: float) -> float:
            estimates = [ridge_least_squares(self.A, y, s, ridge) for (_, y), s in zip(cases, supports)]
            return np.mean([np.mean((x - e) ** 2) for (x, _), e in zip(cases, estimates)])

        self.ridge = min(RIDGES, key=error)

    def settings(self):
        return {"tau": self.tau, "ridge": self.ridge}

    def __call__(self, y, k):
        support = self.estimator(y) > self.tau
        return ridge_least_squares(self.A, y, support, self.ridge), support


class CSENWeightedISTA(ISTAMethod):
    def __init__(self, name: str, A: np.ndarray, estimator: SupportEstimator):
        super().__init__(A)
        self.name, self.estimator = f"{name} + W-ISTA", estimator

    def weights(self, y):
        return prior_weights(self.estimator(y))


class LISTAMethod(Method):
    name = "LISTA"

    def __init__(self, model: nn.Module, tol: float = 1e-3):
        self.model, self.tol = model.cpu().eval(), tol

    @torch.no_grad()
    def reconstruct(self, y: np.ndarray) -> np.ndarray:
        return self.model(torch.as_tensor(y, dtype=torch.float32)[None])[0].numpy().astype(float)

    def calibrate(self, cases):
        estimates = [np.abs(self.reconstruct(y)) for _, y in cases]
        self.tol = _best_cutoff([x for x, _ in cases], estimates, TOLERANCES)

    def settings(self):
        return {"tol": self.tol}

    def __call__(self, y, k):
        x = self.reconstruct(y)
        return x, np.abs(x) > self.tol


def build_methods(A: torch.Tensor, B: torch.Tensor, side: int, models: dict[str, nn.Module]) -> list[Method]:
    """Every method that can run with the trained models available."""
    A_np = A.cpu().numpy().astype(float)
    methods: list[Method] = [OracleOMP(A_np), ISTAMethod(A_np)]
    for name in ("csen1", "csen2"):
        if name in models:
            estimator = SupportEstimator(models[name], B, side)
            methods += [
                CSENLeastSquares(name.upper(), A_np, estimator),
                CSENRidge(name.upper(), A_np, estimator),
                CSENWeightedISTA(name.upper(), A_np, estimator),
            ]
    if "lista" in models:
        methods.append(LISTAMethod(models["lista"]))
    return methods
