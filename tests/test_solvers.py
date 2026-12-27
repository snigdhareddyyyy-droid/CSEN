import numpy as np
import pytest

from csen.solvers import ista, least_squares, omp, prior_weights, ridge_least_squares


@pytest.fixture
def problem():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(64, 256)) / 8
    x = np.zeros(256)
    x[rng.choice(256, 8, replace=False)] = rng.choice([-1, 1], 8) * rng.uniform(1, 2, 8)
    return A, x, A @ x


def test_omp_recovers_a_sparse_signal(problem):
    A, x, y = problem
    x_hat, support = omp(A, y, k=8)
    assert np.allclose(x_hat, x, atol=1e-8)
    assert np.array_equal(support, x != 0)


def test_omp_estimate_is_the_least_squares_fit_on_its_support(problem):
    A, _, y = problem
    noisy = y + np.random.default_rng(1).normal(scale=0.1, size=64)
    x_hat, support = omp(A, noisy, k=20)
    assert support.sum() == 20
    assert np.allclose(x_hat, least_squares(A, noisy, support), atol=1e-8)


def test_omp_handles_k_above_m_and_zero_input(problem):
    A, _, y = problem
    noisy = y + np.random.default_rng(1).normal(scale=0.1, size=64)
    assert omp(A, noisy, k=200)[1].sum() <= 64
    assert not omp(A, np.zeros(64), k=5)[1].any()


@pytest.mark.parametrize("weighted", [False, True])
def test_ista_satisfies_lasso_optimality(problem, weighted):
    A, _, y = problem
    lam = 0.05
    weights = np.random.default_rng(2).uniform(0.5, 2, 256) if weighted else np.ones(256)
    x = ista(A, y, lam, weights if weighted else None, max_iters=20_000, tol=1e-12)
    gradient = A.T @ (y - A @ x)
    active = x != 0
    assert np.allclose(gradient[active], lam * weights[active] * np.sign(x[active]), atol=1e-6)
    assert np.all(np.abs(gradient[~active]) <= lam * weights[~active] + 1e-6)


def test_least_squares_is_exact_on_the_true_support(problem):
    A, x, y = problem
    assert np.allclose(least_squares(A, y, x != 0), x)
    assert not least_squares(A, y, np.zeros(256, dtype=bool)).any()


def test_ridge_matches_least_squares_when_the_penalty_vanishes(problem):
    A, x, y = problem
    assert np.allclose(ridge_least_squares(A, y, x != 0, 1e-10), least_squares(A, y, x != 0), atol=1e-6)
    assert not ridge_least_squares(A, y, np.zeros(256, dtype=bool), 0.1).any()


def test_ridge_is_stable_when_the_support_has_m_entries(problem):
    """Plain least squares amplifies noise hugely when |support| = m."""
    A, x, y = problem
    rng = np.random.default_rng(3)
    plain, ridge = [], []
    for _ in range(50):
        support = x != 0
        support[rng.choice(np.flatnonzero(~support), 56, replace=False)] = True
        noisy = y + rng.normal(scale=0.05, size=64)
        plain.append(np.mean((least_squares(A, noisy, support) - x) ** 2))
        ridge.append(np.mean((ridge_least_squares(A, noisy, support, 0.1) - x) ** 2))
    assert max(ridge) < 0.1 < np.mean(plain)


def test_a_correct_prior_improves_ista(problem):
    A, x, y = problem
    weights = prior_weights(np.where(x != 0, 0.95, 0.05))
    plain, guided = ista(A, y, 0.05), ista(A, y, 0.05, weights)
    assert np.mean((guided - x) ** 2) < np.mean((plain - x) ** 2)
