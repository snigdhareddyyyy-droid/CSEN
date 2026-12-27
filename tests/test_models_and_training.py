import numpy as np
import pytest
import torch

from csen.config import get_config
from csen.data import load_splits
from csen.losses import soft_f1_loss
from csen.models import LISTA, MODEL_NAMES, build_model
from csen.sensing import gaussian_matrix
from csen.solvers import ista
from csen.train import load_checkpoint, save_checkpoint, train_model

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny():
    config = get_config("synthetic", train_size=512, val_size=128, test_size=64, epochs=3)
    return config, load_splits(config)


@pytest.mark.parametrize("name", ["csen1", "csen2"])
@pytest.mark.parametrize("side", [16, 28])
def test_csen_outputs_one_probability_per_entry(name, side):
    out = build_model(name, torch.empty(0))(torch.randn(2, 1, side, side))
    assert out.shape == (2, 1, side, side)
    assert out.min() >= 0 and out.max() <= 1


def test_untrained_lista_equals_ista():
    A = gaussian_matrix(16, 64, seed=0)
    y = torch.randn(1, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        unrolled = LISTA(A, layers=4, lam=0.1)(y)[0].numpy()
    expected = ista(A.numpy(), y[0].numpy(), lam=0.1, max_iters=4, tol=0)
    assert np.allclose(unrolled, expected, atol=1e-5)


def test_soft_f1_loss_limits():
    target = torch.tensor([[1.0, 0.0, 1.0]])
    assert soft_f1_loss(target, target).item() == pytest.approx(0, abs=1e-6)
    assert soft_f1_loss(1 - target, target).item() == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_training_reduces_loss_and_checkpoint_round_trips(name, tiny, tmp_path):
    config, splits = tiny
    model, history = train_model(name, config, splits, CPU, log=lambda _: None)
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    save_checkpoint(tmp_path / "model.pt", name, model, config, history)
    loaded, loaded_config, _ = load_checkpoint(tmp_path / "model.pt")
    assert loaded_config == config
    for before, after in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(before, after)


def test_training_is_reproducible_with_noise(tiny):
    config, splits = tiny
    config = get_config("synthetic", train_size=512, val_size=128, test_size=64, epochs=1, train_snr_db=(10, 30))
    runs = [train_model("csen1", config, splits, CPU, log=lambda _: None)[1] for _ in range(2)]
    assert runs[0] == runs[1]
