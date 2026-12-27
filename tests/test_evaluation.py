import json
import time

import numpy as np
import pytest
import torch

from csen.cli import main
from csen.config import get_config
from csen.data import load_splits
from csen.evaluate import SNR_LEVELS, calibrate, evaluate, sample_signals
from csen.methods import ISTAMethod, Method, OracleOMP
from csen.metrics import score
from csen.sensing import gaussian_matrix


@pytest.fixture(scope="module")
def setup():
    config = get_config("synthetic", train_size=10, val_size=40, test_size=40)
    return config, load_splits(config), gaussian_matrix(config.m, config.n, config.seed).numpy().astype(float)


class Recorder(Method):
    """Remembers what it was given, and optionally sleeps."""

    def __init__(self, name, delay=0.0):
        self.name, self.delay, self.seen = name, delay, []

    def __call__(self, y, k):
        time.sleep(self.delay)
        self.seen.append((y.copy(), k))
        return np.zeros(256), np.zeros(256, dtype=bool)


def test_every_trial_uses_a_different_signal(setup):
    """The notebook scored the first MNIST test image 50 times."""
    config, splits, _ = setup
    recorder = Recorder("recorder")
    evaluate([recorder], config, splits, count=20)
    clean = recorder.seen[1:21]  # the first call is the warm-up
    assert len({y.tobytes() for y, _ in clean}) == 20


def test_methods_share_measurements_and_receive_the_true_sparsity(setup):
    """The notebook gave OMP a random sparsity level."""
    config, splits, _ = setup
    first, second = Recorder("a"), Recorder("b")
    evaluate([first, second], config, splits, count=5)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(first.seen, second.seen))
    expected = (sample_signals(splits.test, 5, config.seed + 10) != 0).sum(dim=1).tolist()
    assert [k for _, k in first.seen[1:6]] == expected


def test_each_method_is_timed_separately_at_every_noise_level(setup):
    """The notebook reused the previous method's time for noisy runs."""
    config, splits, _ = setup
    rows = evaluate([Recorder("slow", 0.01), Recorder("fast")], config, splits, count=3)
    for slow, fast in zip(rows[::2], rows[1::2]):
        assert slow["time_ms"] >= 10 > 5 > fast["time_ms"]
    assert len(rows) == 2 * len(SNR_LEVELS)


def test_score_counts_negative_coefficients():
    x = np.array([-1.0, 0.0, 2.0, 0.0])
    perfect = score(x, x, x != 0)
    assert perfect["f1"] == perfect["accuracy"] == 1 and perfect["mse"] == 0
    missed = score(x, np.maximum(x, 0), x > 0)
    assert missed["recall"] == 0.5 and missed["f1"] == pytest.approx(2 / 3)


def test_sampling_more_signals_than_exist_fails():
    with pytest.raises(ValueError):
        sample_signals(torch.zeros(3, 4), 5, seed=0)


def test_calibration_improves_ista_support(setup):
    config, splits, A = setup
    default, tuned = ISTAMethod(A), ISTAMethod(A)
    calibrate([tuned], config, splits, count=40)
    before = np.mean([r["f1"] for r in evaluate([default], config, splits, count=40)])
    after = np.mean([r["f1"] for r in evaluate([tuned], config, splits, count=40)])
    assert after > before


def test_oracle_omp_degrades_with_noise(setup):
    config, splits, A = setup
    rows = {r["condition"]: r for r in evaluate([OracleOMP(A)], config, splits, count=40)}
    assert rows["clean"]["f1"] > rows["10 dB"]["f1"]


def test_command_line_end_to_end(tmp_path):
    run = ["--run-dir", str(tmp_path)]
    main(["train", "--dataset", "synthetic", "--epochs", "1", "--train-size", "128", *run])
    main(["evaluate", "--signals", "4", "--calibration-signals", "8", *run])
    results = json.loads((tmp_path / "results.json").read_text())
    assert len({r["method"] for r in results["results"]}) == 7
    assert (tmp_path / "mse.png").exists() and (tmp_path / "f1.png").exists()
