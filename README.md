# CSEN: sparse recovery with a learned support prior

**[Try the live demo](https://snigdhareddyyyy-droid.github.io/CSEN/)**: draw a digit and
watch it being recovered from a quarter of its measurements, in your browser.

Compressive sensing recovers a signal `x` with `n` entries from only `m < n`
linear measurements `y = Ax + noise`. That is possible when `x` is sparse, and
much easier once you know *which* entries are nonzero (its **support**).

This project trains small convolutional networks (CSENs) to predict the support
directly from the measurements. It then uses the prediction to reconstruct the
signal, and compares the result with classical and learned solvers on MNIST
digits and synthetic sparse signals.

It is a PyTorch reimplementation, for a course project, of ideas from Yamaç et
al., *Convolutional Sparse Support Estimator Network (CSEN): From
Energy-Efficient Support Estimation to Learning-Aided Compressive Sensing*, IEEE
TNNLS 34(1), 2023.

## Architecture

```mermaid
flowchart LR
    x["signal x (n)"] -->|"A, plus noise"| y["measurements y (m)"]
    y -->|"LMMSE proxy"| p["proxy image"]
    p --> C["CSEN1 / CSEN2"]
    C --> s["support probabilities"]
    s -->|"threshold"| LS["least squares, plain or ridge"]
    s -->|"as l1 weights"| W["weighted ISTA"]
    y --> LS & W
    y --> B["baselines: OMP, ISTA, LISTA"]
    LS & W & B --> r["estimate and support"]
```

| Network | Structure | Parameters |
|---|---|---|
| CSEN1 | three 3×3 convolutions (48, 24, 1 filters) | 11,089 |
| CSEN2 | adds one max-pool / upsample stage for a wider view | 21,505 |
| LISTA | four unrolled ISTA layers with learned matrices | 212,996 (n=256), 1,997,636 (n=784) |

The CSENs are fully convolutional, so their size does not depend on `n`.

## Results

Averages over 500 test signals with `m/n = 0.25`. Lower MSE and higher F1 are
better. The first two tables use networks trained without noise. Full tables,
including 20 and 30 dB, are in [`results/`](results); folders ending in `-noise`
hold the noise-trained networks. Runtimes are per signal on a laptop CPU.

### MNIST (n = 784, m = 196)

| Method | F1, clean | F1, 10 dB | MSE, clean | MSE, 10 dB | Time (ms) |
|---|---|---|---|---|---|
| OMP (oracle k) | 0.281 | 0.263 | 0.2161 | 0.2452 | 6.72 |
| ISTA | 0.433 | 0.407 | 0.0805 | 0.0853 | 22.73 |
| CSEN1 + LS | 0.893 | 0.877 | 0.0863 | 0.3973 | 2.40 |
| CSEN1 + ridge LS | 0.893 | 0.877 | 0.0142 | 0.0368 | 0.45 |
| CSEN1 + W-ISTA | 0.897 | 0.818 | 0.0120 | 0.0453 | 22.36 |
| CSEN2 + LS | 0.921 | 0.906 | 0.0159 | 0.6258 | 2.59 |
| CSEN2 + ridge LS | 0.921 | 0.906 | 0.0094 | 0.0316 | 0.59 |
| CSEN2 + W-ISTA | 0.933 | 0.847 | 0.0072 | 0.0401 | 22.40 |
| LISTA | 0.945 | 0.851 | 0.0021 | 0.0132 | 0.06 |

![MNIST reconstruction error by noise level](results/mnist/mse.png)

- **The learned prior helps on images.** Giving ISTA the CSEN2 prior cuts its
  clean error about 11 times (0.081 to 0.007) and lifts F1 from 0.43 to 0.93.
- **LISTA reconstructs best overall**, and fastest, but has about 93 times as many
  parameters as CSEN2.
- **CSEN2 + LS finds the support best at 10 dB** (F1 0.906), yet its MSE is the
  worst there. A few digits cause this: the least-squares step is unstable when
  the predicted support has close to `m` entries. For CSEN2 at 10 dB the median
  error is 0.05, but one digit reaches 212.

### Synthetic signals (n = 256, m = 64)

| Method | F1, clean | F1, 10 dB | MSE, clean | MSE, 10 dB | Time (ms) |
|---|---|---|---|---|---|
| OMP (oracle k) | 0.764 | 0.459 | 0.0231 | 0.0520 | 0.29 |
| ISTA | 0.682 | 0.491 | 0.0149 | 0.0293 | 4.88 |
| CSEN1 + LS | 0.406 | 0.378 | 0.0326 | 0.0403 | 0.16 |
| CSEN1 + ridge LS | 0.406 | 0.378 | 0.0326 | 0.0403 | 0.14 |
| CSEN1 + W-ISTA | 0.621 | 0.437 | 0.0203 | 0.0385 | 5.05 |
| CSEN2 + LS | 0.395 | 0.370 | 0.0346 | 0.0411 | 0.24 |
| CSEN2 + ridge LS | 0.395 | 0.370 | 0.0346 | 0.0411 | 0.22 |
| CSEN2 + W-ISTA | 0.632 | 0.442 | 0.0194 | 0.0370 | 5.03 |
| LISTA | 0.561 | 0.462 | 0.0234 | 0.0343 | 0.04 |

![Synthetic support F1 by noise level](results/synthetic/f1.png)

- **CSENs do not help here.** Plain ISTA beats every CSEN variant on both MSE and
  F1. The supports are random, so there is no spatial pattern to learn.
- **OMP has the best clean F1**, helped by being told the true sparsity, but loses
  that lead under noise.

### Two improvements

**Ridge least squares** adds a small penalty to the least-squares step. **Noise
training** shows the networks measurements at a random 10 to 30 dB SNR. This is
the MSE (± standard error) on MNIST at 10 dB:

| Method | Trained clean | Trained with noise |
|---|---|---|
| CSEN1 + LS | 0.397 ± 0.120 (F1 0.877) | 0.306 ± 0.062 (F1 0.878) |
| CSEN1 + ridge LS | 0.037 ± 0.001 (F1 0.877) | 0.037 ± 0.001 (F1 0.878) |
| CSEN2 + LS | 0.626 ± 0.425 (F1 0.906) | 2.119 ± 1.356 (F1 0.907) |
| CSEN2 + ridge LS | 0.032 ± 0.001 (F1 0.906) | 0.031 ± 0.001 (F1 0.907) |
| CSEN2 + W-ISTA | 0.040 ± 0.001 (F1 0.847) | 0.041 ± 0.001 (F1 0.847) |
| LISTA | 0.013 ± 0.000 (F1 0.851) | 0.007 ± 0.000 (F1 0.908) |

- **The ridge penalty fixes the instability.** It cuts CSEN2's error about 20 times
  at 10 dB. The predicted support, and so F1, is unchanged.
- **Noise training helps LISTA, not the CSENs.** LISTA's error at 10 dB falls by
  about 45%, for a slightly higher clean error (0.0021 to 0.0027). CSEN support
  scores barely move.
- **The plain least-squares rows are dominated by a few extreme digits**, so the
  differences between their two columns are not meaningful.
- **Neither change makes a real difference on synthetic signals.**

## Implementation

| File in `src/csen` | Responsibility |
|---|---|
| `config.py` | All experiment settings and the two dataset presets |
| `data.py` | MNIST and synthetic signals, with separate train/validation/test sets |
| `sensing.py` | Sensing matrix, measurements, noise and proxy |
| `models.py` | CSEN1, CSEN2 and LISTA |
| `losses.py` | MSE plus soft-F1 loss |
| `solvers.py` | Least squares (plain and ridge), OMP, ISTA and weighted ISTA |
| `methods.py` | The nine methods behind one interface, and their calibration |
| `train.py` | Training loop and checkpoints |
| `evaluate.py`, `metrics.py`, `plots.py` | Comparison, scoring and figures |
| `export.py` | Writes the browser demo's model and its test fixture |
| `cli.py` | The `csen` command |

**Proxy.** The network's input is `(AᵀA + λI)⁻¹Aᵀy`, reshaped to an image. It is
computed in the equivalent form `Aᵀ(AAᵀ + λI)⁻¹y`, which inverts a smaller matrix.

**Training.** CSENs minimise `MSE + w · (1 − soft F1)` against the true support
mask. LISTA minimises the MSE of the signal, and starts from weights that make it
identical to ISTA. The epoch with the best validation loss is kept.

**Weighted ISTA.** Each entry's l1 penalty is scaled by `1 / (probability + ε)`,
so entries the network believes in are penalised less.

**Evaluation.**
- Every method sees the same test signals and the same noisy measurements.
- Thresholds, `λ` and the ridge penalty are chosen on validation signals, never on test signals.
- Support is scored by one rule for all methods and noise levels.
- OMP is told the true sparsity, an advantage no other method gets.

## Usage

Requires Python 3.10 or newer.

```bash
pip install -e ".[dev]"
```

```bash
csen train --dataset mnist --run-dir runs/mnist
```

```bash
csen evaluate --run-dir runs/mnist
```

Use `--dataset synthetic` for the other experiment and `--train-snr 10 30` to
train with noise. `evaluate` writes `results.json`, `results.md` and figures to
the run folder. MNIST is downloaded to `data/` on first use.

```bash
pytest
```

## Browser demo

`docs/` is a static page where you draw a digit, compress it to 196 measurements
and watch it being recovered. CSEN2 and the solvers run in plain JavaScript, with
no server and no libraries. To try it locally, run this and open
<http://localhost:8000>:

```bash
python3 -m http.server --directory docs
```

`docs/model/` holds the noise-trained CSEN2 and its sensing matrix (about 700 KB).
After retraining, evaluate the run and then export it again:

```bash
csen export --run-dir runs/mnist-noise
```

The JavaScript results are checked against Python's (needs Node.js):

```bash
node --test tests/demo.test.mjs
```

## Corrections to the original coursework

The original notebook had errors that affected its reported numbers. Each is
fixed here:

| Original behaviour | Now |
|---|---|
| All 50 MNIST trials scored the same test image | Every trial uses a different image |
| Synthetic training labels marked negative coefficients as zero | The support is every nonzero entry |
| F1 used different rules for clean and noisy CSEN results | One rule everywhere |
| OMP got a random sparsity (synthetic) or a fixed 20 (MNIST) | OMP gets the true sparsity |
| Some noisy runtimes were copied from another method | Each method is timed itself |
| The loss and proxy differed from the written report | They match the report |
| No fixed seeds, validation set or saved models | All three added |

## Limitations

- A trained network only works with the sensing matrix it was trained on.
- Synthetic supports are random, so a convolution has no spatial pattern to learn.
- Results come from one random seed and one measurement ratio.
- On MNIST every network was still improving at its last epoch (10), so longer
  training may help.
- GPU training is seeded but not guaranteed to be bit-for-bit repeatable.
