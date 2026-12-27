"""Export a trained CSEN2 for the browser demo in docs/.

model.bin holds little-endian float32 arrays back to back, in the order that
model.json lists them. fixture.json holds Python's answers for a few test digits,
so the JavaScript version can be checked against them.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST

from csen.methods import CSENRidge, CSENWeightedISTA, ISTAMethod, SupportEstimator
from csen.sensing import add_noise, gaussian_matrix, measure, proxy_matrix
from csen.train import load_checkpoint


def _rounded(values: np.ndarray) -> list[float]:
    return np.round(np.asarray(values, dtype=float), 6).tolist()


def export_demo(run_dir: Path, data_dir: str, model_dir: Path, fixture_path: Path) -> None:
    model, config, _ = load_checkpoint(run_dir / "csen2.pt")
    if config.dataset != "mnist" or config.proxy != "lmmse":
        raise ValueError("the demo needs a CSEN2 trained on MNIST with the LMMSE proxy")
    settings = json.loads((run_dir / "results.json").read_text())["settings"]
    A = gaussian_matrix(config.m, config.n, config.seed)
    A_np = A.numpy().astype(float)

    # One example of each digit, from the test set the network never saw.
    test = MNIST(root=data_dir, train=False, download=True)
    first = [int((test.targets == digit).nonzero()[0]) for digit in range(10)]
    examples = test.data[first].flatten(1)

    arrays = {"A": A} | dict(model.state_dict())
    manifest = {
        "side": config.side,
        "m": config.m,
        "proxyLam": config.proxy_lam,
        "lipschitz": float(np.linalg.norm(A_np, ord=2) ** 2),
        "ridge": settings["CSEN2 + ridge LS"],
        "weightedIsta": settings["CSEN2 + W-ISTA"],
        "ista": settings["ISTA"],
        "arrays": [{"name": name, "shape": list(array.shape)} for name, array in arrays.items()],
        "examples": examples.tolist(),
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.json").write_text(json.dumps(manifest, separators=(",", ":")))
    (model_dir / "model.bin").write_bytes(b"".join(a.numpy().astype("<f4").tobytes() for a in arrays.values()))

    estimator = SupportEstimator(model, proxy_matrix(A, config.proxy, config.proxy_lam), config.side)
    ridge = CSENRidge("CSEN2", A_np, estimator, **settings["CSEN2 + ridge LS"])
    weighted = CSENWeightedISTA("CSEN2", A_np, estimator)
    weighted.lam, weighted.tol = settings["CSEN2 + W-ISTA"].values()
    plain = ISTAMethod(A_np, **settings["ISTA"])

    x = examples[[2, 7]].float() / 255
    clean = measure(x, A)
    noisy = add_noise(clean, 10, torch.Generator().manual_seed(0))
    cases = []
    for y in torch.stack([clean[0], noisy[1]]).numpy().astype(float):
        cases.append(
            {
                "y": y.tolist(),
                "probabilities": _rounded(estimator(y)),
                "ridge": _rounded(ridge(y, 0)[0]),
                "weightedIsta": _rounded(weighted(y, 0)[0]),
                "ista": _rounded(plain(y, 0)[0]),
            }
        )
    fixture_path.write_text(json.dumps(cases, separators=(",", ":")))
