"""Classical sparse recovery solvers for a single measurement vector (NumPy)."""

import numpy as np


def least_squares(A: np.ndarray, y: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Least-squares fit using only the columns in a boolean support mask.

    With more than m selected columns the fit is underdetermined, and this
    returns the minimum-norm solution.
    """
    x = np.zeros(A.shape[1])
    if support.any():
        x[support] = np.linalg.lstsq(A[:, support], y, rcond=None)[0]
    return x


def ridge_least_squares(A: np.ndarray, y: np.ndarray, support: np.ndarray, ridge: float) -> np.ndarray:
    """Least squares on a support, plus a penalty ridge * ||x||^2 (ridge > 0).

    The penalty bounds the solution when the selected columns are nearly
    dependent, as happens when their number is close to m.
    """
    x = np.zeros(A.shape[1])
    if support.any():
        A_S = A[:, support]
        x[support] = np.linalg.solve(A_S.T @ A_S + ridge * np.eye(A_S.shape[1]), A_S.T @ y)
    return x


def omp(A: np.ndarray, y: np.ndarray, k: int, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonal Matching Pursuit. Returns the estimate and its support mask.

    Stops after k atoms, or once the residual falls below tol * ||y||. A growing
    QR factorisation avoids solving a new least-squares problem at every step.
    """
    m, n = A.shape
    k = min(k, m)
    Q, R = np.zeros((m, k)), np.zeros((k, k))
    chosen: list[int] = []
    residual = y.astype(float).copy()
    column_norms = np.linalg.norm(A, axis=0)

    for step in range(k):
        if np.linalg.norm(residual) <= tol * np.linalg.norm(y):
            break
        scores = np.abs(A.T @ residual) / column_norms
        scores[chosen] = -1
        atom = int(scores.argmax())

        q = A[:, atom].astype(float).copy()
        for _ in range(2):  # the second pass restores orthogonality lost to rounding
            overlap = Q[:, :step].T @ q
            q -= Q[:, :step] @ overlap
            R[:step, step] += overlap
        R[step, step] = np.linalg.norm(q)
        if R[step, step] < 1e-10 * column_norms[atom]:
            break  # the atom adds nothing new
        Q[:, step] = q / R[step, step]
        residual -= Q[:, step] * (Q[:, step] @ residual)
        chosen.append(atom)

    x, support = np.zeros(n), np.zeros(n, dtype=bool)
    if chosen:
        size = len(chosen)
        x[chosen] = np.linalg.solve(R[:size, :size], Q[:, :size].T @ y)
        support[chosen] = True
    return x, support


def ista(
    A: np.ndarray,
    y: np.ndarray,
    lam: float,
    weights: np.ndarray | None = None,
    max_iters: int = 500,
    tol: float = 1e-5,
    lipschitz: float | None = None,
) -> np.ndarray:
    """Minimise 0.5 * ||Ax - y||^2 + lam * ||w * x||_1 by proximal gradient descent.

    `weights=None` is plain ISTA. Stops early once the relative change is below tol.
    Pass `lipschitz` (the squared spectral norm of A) to avoid recomputing it.
    """
    step = 1 / (np.linalg.norm(A, ord=2) ** 2 if lipschitz is None else lipschitz)
    threshold = lam * step * (1.0 if weights is None else weights)
    x = np.zeros(A.shape[1])
    for _ in range(max_iters):
        z = x - step * (A.T @ (A @ x - y))
        updated = np.sign(z) * np.maximum(np.abs(z) - threshold, 0)
        change = np.linalg.norm(updated - x)
        x = updated
        if change <= tol * max(np.linalg.norm(x), 1e-12):
            break
    return x


def prior_weights(probabilities: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Turn support probabilities into l1 weights: likely entries are penalised less."""
    weights = 1 / (probabilities + eps)
    return weights / weights.mean()
