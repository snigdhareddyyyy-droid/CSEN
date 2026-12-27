// Compressive sensing maths for the demo. Mirrors the Python package and has no
// dependencies. Matrices are row-major typed arrays; A is m x n.

export function parseModel(manifest, buffer) {
  const arrays = {};
  let offset = 0;
  for (const { name, shape } of manifest.arrays) {
    const length = shape.reduce((a, b) => a * b, 1);
    arrays[name] = { shape, data: Float64Array.from(new Float32Array(buffer, offset, length)) };
    offset += 4 * length;
  }
  const { A, ...weights } = arrays;
  return { ...manifest, n: manifest.side ** 2, A: A.data, weights };
}

export function measure({ A, m, n }, x) {
  const y = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let sum = 0;
    for (let j = 0, row = i * n; j < n; j++) sum += A[row + j] * x[j];
    y[i] = sum;
  }
  return y;
}

function backProject({ A, m, n }, r) {
  const x = new Float64Array(n);
  for (let i = 0; i < m; i++) {
    for (let j = 0, row = i * n; j < n; j++) x[j] += A[row + j] * r[i];
  }
  return x;
}

function gaussian() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

export function addNoise(y, snrDb) {
  if (snrDb === null) return y;
  const power = y.reduce((sum, v) => sum + v * v, 0) / y.length;
  const sigma = Math.sqrt(power / 10 ** (snrDb / 10));
  return y.map((v) => v + sigma * gaussian());
}

// Solve K z = b for symmetric positive definite K, overwriting K (Cholesky).
function solvePositiveDefinite(K, b) {
  const size = b.length;
  const z = Float64Array.from(b);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = K[i * size + j];
      for (let k = 0; k < j; k++) sum -= K[i * size + k] * K[j * size + k];
      K[i * size + j] = i === j ? Math.sqrt(sum) : sum / K[j * size + j];
    }
  }
  for (let i = 0; i < size; i++) {
    for (let k = 0; k < i; k++) z[i] -= K[i * size + k] * z[k];
    z[i] /= K[i * size + i];
  }
  for (let i = size - 1; i >= 0; i--) {
    for (let k = i + 1; k < size; k++) z[i] -= K[k * size + i] * z[k];
    z[i] /= K[i * size + i];
  }
  return z;
}

// Ridge least squares on the columns where support[j] is true, computed as
// x = S A' (A S A' + ridge I)^-1 y. With every column this is the LMMSE proxy.
export function ridgeSolve(model, y, support, ridge) {
  const { A, m, n } = model;
  const columns = [];
  for (let j = 0; j < n; j++) if (support[j]) columns.push(j);
  const K = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let k = 0; k <= i; k++) {
      let sum = i === k ? ridge : 0;
      for (const j of columns) sum += A[i * n + j] * A[k * n + j];
      K[i * m + k] = sum;
    }
  }
  return backProject(model, solvePositiveDefinite(K, y)).map((v, j) => (support[j] ? v : 0));
}

// Images below are { data, channels, side }.

function convolve(image, weight, bias) {
  const [outChannels, inChannels] = weight.shape;
  const { side } = image;
  const area = side * side;
  const data = new Float64Array(outChannels * area);
  for (let o = 0; o < outChannels; o++) {
    data.fill(bias.data[o], o * area, (o + 1) * area);
    for (let c = 0; c < inChannels; c++) {
      for (let tap = 0; tap < 9; tap++) {
        const w = weight.data[(o * inChannels + c) * 9 + tap];
        const dy = Math.floor(tap / 3) - 1;
        const dx = (tap % 3) - 1;
        for (let r = Math.max(0, -dy); r < Math.min(side, side - dy); r++) {
          const out = o * area + r * side;
          const src = c * area + (r + dy) * side + dx;
          for (let q = Math.max(0, -dx); q < Math.min(side, side - dx); q++) {
            data[out + q] += w * image.data[src + q];
          }
        }
      }
    }
  }
  return { data, channels: outChannels, side };
}

function relu(image) {
  return { ...image, data: image.data.map((v) => Math.max(0, v)) };
}

function maxPool({ data, channels, side }) {
  const half = side / 2;
  const out = new Float64Array(channels * half * half).fill(-Infinity);
  for (let c = 0; c < channels; c++) {
    for (let r = 0; r < side; r++) {
      for (let q = 0; q < side; q++) {
        const target = (c * half + (r >> 1)) * half + (q >> 1);
        out[target] = Math.max(out[target], data[(c * side + r) * side + q]);
      }
    }
  }
  return { data: out, channels, side: half };
}

// Bilinear 2x upsampling, matching PyTorch with align_corners=False.
function upsample({ data, channels, side }) {
  const big = side * 2;
  const taps = Array.from({ length: big }, (_, i) => {
    const position = Math.max(0, (i + 0.5) / 2 - 0.5);
    const low = Math.floor(position);
    return [low, Math.min(low + 1, side - 1), position - low];
  });
  const out = new Float64Array(channels * big * big);
  for (let c = 0; c < channels; c++) {
    const at = (r, q) => data[(c * side + r) * side + q];
    taps.forEach(([r0, r1, fr], r) => {
      taps.forEach(([q0, q1, fq], q) => {
        out[(c * big + r) * big + q] =
          (1 - fr) * ((1 - fq) * at(r0, q0) + fq * at(r0, q1)) + fr * ((1 - fq) * at(r1, q0) + fq * at(r1, q1));
      });
    });
  }
  return { data: out, channels, side: big };
}

// CSEN2: the probability that each pixel is part of the digit.
export function supportProbabilities(model, y) {
  const everything = new Array(model.n).fill(true);
  const conv = (layer, image) => convolve(image, model.weights[`net.${layer}.weight`], model.weights[`net.${layer}.bias`]);
  let image = { data: ridgeSolve(model, y, everything, model.proxyLam), channels: 1, side: model.side };
  image = relu(conv(2, relu(conv(0, image))));
  image = upsample(relu(conv(5, maxPool(image))));
  image = conv(10, relu(conv(8, image)));
  return image.data.map((v) => 1 / (1 + Math.exp(-v)));
}

export function priorWeights(probabilities, eps = 1e-3) {
  const weights = probabilities.map((p) => 1 / (p + eps));
  const mean = weights.reduce((a, b) => a + b, 0) / weights.length;
  return weights.map((w) => w / mean);
}

export function ista(model, y, lam, weights = null, maxIters = 500, tol = 1e-5) {
  const step = 1 / model.lipschitz;
  let x = new Float64Array(model.n);
  for (let iteration = 0; iteration < maxIters; iteration++) {
    const gradient = backProject(model, measure(model, x).map((v, i) => v - y[i]));
    let change = 0;
    let norm = 0;
    const updated = x.map((v, j) => {
      const z = v - step * gradient[j];
      const next = Math.sign(z) * Math.max(Math.abs(z) - lam * step * (weights ? weights[j] : 1), 0);
      change += (next - v) ** 2;
      norm += next * next;
      return next;
    });
    x = updated;
    if (Math.sqrt(change) <= tol * Math.max(Math.sqrt(norm), 1e-12)) break;
  }
  return x;
}

export function recoverAll(model, y) {
  const probabilities = supportProbabilities(model, y);
  const support = probabilities.map((p) => (p > model.ridge.tau ? 1 : 0));
  const magnitudeSupport = (x, tol) => x.map((v) => (Math.abs(v) > tol ? 1 : 0));
  const weighted = ista(model, y, model.weightedIsta.lam, priorWeights(probabilities));
  const plain = ista(model, y, model.ista.lam);
  return {
    probabilities,
    ridge: { x: ridgeSolve(model, y, support, model.ridge.ridge), support },
    weightedIsta: { x: weighted, support: magnitudeSupport(weighted, model.weightedIsta.tol) },
    ista: { x: plain, support: magnitudeSupport(plain, model.ista.tol) },
  };
}

export function score(truth, { x, support }) {
  let error = 0;
  let hits = 0;
  let total = 0;
  truth.forEach((v, j) => {
    const nonzero = v !== 0 ? 1 : 0;
    error += (v - x[j]) ** 2;
    hits += nonzero * support[j];
    total += nonzero + support[j];
  });
  return { mse: error / truth.length, f1: total ? (2 * hits) / total : 1 };
}

// Prepare a square drawing (values 0..1) the way MNIST was: scale the longest
// edge to 20 pixels, then put the centre of mass in the middle of 28 x 28.
// Returns null for an empty drawing.
export function toMnist(pixels, size) {
  let [top, left, bottom, right] = [size, size, -1, -1];
  for (let r = 0; r < size; r++) {
    for (let q = 0; q < size; q++) {
      if (pixels[r * size + q] > 0) {
        top = Math.min(top, r);
        bottom = Math.max(bottom, r);
        left = Math.min(left, q);
        right = Math.max(right, q);
      }
    }
  }
  if (bottom < 0) return null;
  const height = bottom - top + 1;
  const width = right - left + 1;
  const scale = Math.max(height, width) / 20;
  const rows = Math.max(1, Math.round(height / scale));
  const cols = Math.max(1, Math.round(width / scale));

  const small = new Float64Array(rows * cols);
  let [mass, massR, massQ] = [0, 0, 0];
  for (let r = 0; r < rows; r++) {
    for (let q = 0; q < cols; q++) {
      const r0 = top + Math.floor((r * height) / rows);
      const r1 = Math.max(r0 + 1, top + Math.floor(((r + 1) * height) / rows));
      const q0 = left + Math.floor((q * width) / cols);
      const q1 = Math.max(q0 + 1, left + Math.floor(((q + 1) * width) / cols));
      let sum = 0;
      for (let i = r0; i < r1; i++) for (let k = q0; k < q1; k++) sum += pixels[i * size + k];
      const value = sum / ((r1 - r0) * (q1 - q0));
      small[r * cols + q] = value;
      mass += value;
      massR += value * r;
      massQ += value * q;
    }
  }
  const place = (centre, length) => Math.min(28 - length, Math.max(0, Math.round(13.5 - centre)));
  const offsetR = place(massR / mass, rows);
  const offsetQ = place(massQ / mass, cols);
  const image = new Float64Array(784);
  for (let r = 0; r < rows; r++) {
    for (let q = 0; q < cols; q++) {
      image[(r + offsetR) * 28 + q + offsetQ] = Math.round(small[r * cols + q] * 255) / 255;
    }
  }
  return image;
}
