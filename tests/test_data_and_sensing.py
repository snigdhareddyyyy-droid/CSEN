import pytest
import torch

from csen.config import get_config
from csen.data import load_splits, support_mask, synthetic_signals
from csen.sensing import add_noise, gaussian_matrix, make_proxy, measure, proxy_matrix


def test_support_mask_includes_negative_values():
    """The notebook used x > 0, which labelled negative coefficients as empty."""
    x = torch.tensor([[-2.0, 0.0, 0.5]])
    assert support_mask(x).tolist() == [[1, 0, 1]]


def test_synthetic_signals_have_requested_sparsity_and_both_signs():
    x = synthetic_signals(2000, 256, (10, 30), seed=0)
    k = (x != 0).sum(dim=1)
    assert k.min() == 10 and k.max() == 30
    negative_share = (x < 0).sum() / (x != 0).sum()
    assert 0.45 < negative_share < 0.55


def test_synthetic_splits_are_reproducible_and_disjoint():
    config = get_config("synthetic", train_size=50, val_size=20, test_size=20)
    first, second = load_splits(config), load_splits(config)
    assert torch.equal(first.train, second.train)
    rows = torch.cat([first.train, first.val, first.test])
    assert len(rows.unique(dim=0)) == 90


@pytest.mark.parametrize("snr_db", [10, 20, 30])
def test_noise_matches_requested_snr(snr_db):
    y = torch.randn(200, 500, generator=torch.Generator().manual_seed(0))
    noise = add_noise(y, snr_db, torch.Generator().manual_seed(1)) - y
    measured = 10 * torch.log10(y.pow(2).mean() / noise.pow(2).mean())
    assert measured.item() == pytest.approx(snr_db, abs=0.2)


def test_lmmse_proxy_matches_textbook_formula():
    A, lam = gaussian_matrix(8, 16, seed=0), 0.1
    expected = torch.linalg.inv(A.T @ A + lam * torch.eye(16)) @ A.T
    assert torch.allclose(proxy_matrix(A, "lmmse", lam), expected, atol=1e-4)


def test_batched_proxy_matches_single_signal_maths():
    A = gaussian_matrix(8, 16, seed=0)
    x = torch.randn(3, 16)
    proxy = make_proxy(measure(x, A), proxy_matrix(A, "adjoint", 0), side=4)
    assert proxy.shape == (3, 1, 4, 4)
    assert torch.allclose(proxy[1].flatten(), A.T @ (A @ x[1]), atol=1e-5)
