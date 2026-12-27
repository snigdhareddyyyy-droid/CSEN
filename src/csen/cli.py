"""Command line: `csen train`, `csen evaluate`, and `csen export` for the web demo."""

import argparse
import json
from pathlib import Path

from csen.config import PRESETS, get_config
from csen.data import load_splits
from csen.evaluate import calibrate, evaluate, format_table
from csen.export import export_demo
from csen.methods import build_methods
from csen.models import MODEL_NAMES
from csen.plots import LABELS, plot_metric
from csen.sensing import gaussian_matrix, proxy_matrix
from csen.train import load_checkpoint, save_checkpoint, train_model


def run_train(args: argparse.Namespace) -> None:
    config = get_config(
        args.dataset,
        epochs=args.epochs,
        train_size=args.train_size,
        measurement_ratio=args.measurement_ratio,
        seed=args.seed,
        train_snr_db=tuple(args.train_snr) if args.train_snr else None,
    )
    splits = load_splits(config, args.data_dir)
    for name in args.models:
        model, history = train_model(name, config, splits)
        path = Path(args.run_dir) / f"{name}.pt"
        save_checkpoint(path, name, model, config, history)
        print(f"saved {path}")


def run_evaluate(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    loaded = {name: load_checkpoint(run_dir / f"{name}.pt") for name in MODEL_NAMES if (run_dir / f"{name}.pt").exists()}
    if not loaded:
        raise SystemExit(f"no checkpoints in {run_dir}; run `csen train` first")
    configs = [config for _, config, _ in loaded.values()]
    if any(config != configs[0] for config in configs):
        raise SystemExit(f"checkpoints in {run_dir} were trained with different settings; retrain them together")
    config = configs[0]

    splits = load_splits(config, args.data_dir)
    A = gaussian_matrix(config.m, config.n, config.seed)
    B = proxy_matrix(A, config.proxy, config.proxy_lam)
    methods = build_methods(A, B, config.side, {name: model for name, (model, _, _) in loaded.items()})
    calibrate(methods, config, splits, args.calibration_signals)
    rows = evaluate(methods, config, splits, args.signals)

    results = {"config": config.to_dict(), "settings": {m.name: m.settings() for m in methods}, "results": rows}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    (run_dir / "results.md").write_text(format_table(rows) + "\n")
    for metric in LABELS:
        plot_metric(rows, metric, f"{config.dataset}, m/n = {config.measurement_ratio}", run_dir / f"{metric}.png")
    print(format_table(rows))


def run_export(args: argparse.Namespace) -> None:
    export_demo(Path(args.run_dir), args.data_dir, Path("docs/model"), Path("tests/demo_fixture.json"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="csen", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train networks and save checkpoints")
    train.add_argument("--dataset", choices=PRESETS, required=True)
    train.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    train.add_argument("--epochs", type=int)
    train.add_argument("--train-size", type=int)
    train.add_argument("--measurement-ratio", type=float)
    train.add_argument("--seed", type=int)
    train.add_argument("--train-snr", nargs=2, type=float, metavar=("LOW", "HIGH"), help="train with noise in this dB range")
    train.set_defaults(run=run_train)

    test = commands.add_parser("evaluate", help="calibrate, compare all methods and draw figures")
    test.add_argument("--signals", type=int, default=500, help="test signals per noise level")
    test.add_argument("--calibration-signals", type=int, default=100)
    test.set_defaults(run=run_evaluate)

    export = commands.add_parser("export", help="write the browser demo's model to docs/ (run from the repo root)")
    export.set_defaults(run=run_export)

    for command in (train, test, export):
        command.add_argument("--run-dir", required=True, help="folder for checkpoints and results")
        command.add_argument("--data-dir", default="data", help="where MNIST is stored or downloaded")

    args = parser.parse_args(argv)
    args.run(args)
