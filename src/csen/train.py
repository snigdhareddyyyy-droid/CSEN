"""Training for all three networks, plus checkpoint saving and loading."""

import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from csen.config import ExperimentConfig
from csen.data import Splits, support_mask
from csen.losses import support_loss
from csen.models import build_model
from csen.sensing import add_noise, gaussian_matrix, make_proxy, measure, proxy_matrix


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batch_loss(name, model, x, y, B, config) -> torch.Tensor:
    """CSENs learn the support mask from the proxy; LISTA learns the signal from y."""
    if name == "lista":
        return F.mse_loss(model(y), x)
    target = support_mask(x).view(-1, 1, config.side, config.side)
    return support_loss(model(make_proxy(y, B, config.side)), target, config.f1_weight)


def train_model(
    name: str,
    config: ExperimentConfig,
    splits: Splits,
    device: torch.device | None = None,
    log=print,
) -> tuple[nn.Module, list[dict]]:
    """Train one network and return it with the weights of its best validation epoch."""
    device = device or pick_device()
    A = gaussian_matrix(config.m, config.n, config.seed)
    B = proxy_matrix(A, config.proxy, config.proxy_lam).to(device)
    torch.manual_seed(config.seed)
    model = build_model(name, A).to(device)
    A = A.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(config.seed + 2)

    def simulate(x: torch.Tensor, noise_generator: torch.Generator) -> torch.Tensor:
        y = measure(x, A)
        if config.train_snr_db is None:
            return y
        low, high = config.train_snr_db
        snr = low + (high - low) * torch.rand(len(x), 1, generator=noise_generator)
        return add_noise(y, snr, noise_generator)

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        # Same noise every epoch, so that epochs are comparable.
        noise_generator = torch.Generator().manual_seed(config.seed + 3)
        total = 0.0
        for x in splits.val.split(512):
            x = x.to(device)
            y = simulate(x, noise_generator)
            total += batch_loss(name, model, x, y, B, config).item() * len(x)
        return total / len(splits.val)

    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(1, config.epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(splits.train), generator=generator).split(config.batch_size):
            x = splits.train[index].to(device)
            loss = batch_loss(name, model, x, simulate(x, generator), B, config)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        record = {"epoch": epoch, "train_loss": total / len(splits.train), "val_loss": validate()}
        history.append(record)
        log(f"{name} {epoch}/{config.epochs}  train {record['train_loss']:.5f}  val {record['val_loss']:.5f}")
        if record["val_loss"] < best_loss:
            best_loss, best_state = record["val_loss"], copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError(f"{name}: validation loss was never finite")
    model.load_state_dict(best_state)
    return model.cpu().eval(), history


def save_checkpoint(path: Path, name: str, model: nn.Module, config: ExperimentConfig, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "state": model.state_dict(), "config": config.to_dict(), "history": history}, path)


def load_checkpoint(path: Path) -> tuple[nn.Module, ExperimentConfig, list[dict]]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = ExperimentConfig.from_dict(saved["config"])
    model = build_model(saved["name"], gaussian_matrix(config.m, config.n, config.seed))
    model.load_state_dict(saved["state"])
    return model.eval(), config, saved["history"]
