import { addNoise, measure, parseModel, recoverAll, score, toMnist } from "./recovery.js";

const $ = (selector) => document.querySelector(selector);
const pad = $("#pad");
const ink = pad.getContext("2d", { willReadFrequently: true });
const status = $("#status");
const PROMPT = "Draw a digit, or pick an example.";
const METHODS = ["ridge", "weightedIsta", "ista"];

let model = null;
let digit = null; // the current 28 x 28 image, or null when the pad is empty
let pending = 0;

function paint(id, values, colour) {
  const context = $(`#${id}`).getContext("2d");
  const { width, height } = context.canvas;
  const image = context.createImageData(width, height);
  values.forEach((v, i) => image.data.set([...colour(v), 255], 4 * i));
  context.putImageData(image, 0, 0);
}

const grey = (v) => Array(3).fill(255 * Math.min(1, Math.max(0, v)));

// Orange for negative, blue for positive, black at zero.
function signed(limit) {
  return (v) => {
    const strength = Math.min(1, Math.abs(v) / limit);
    return (v < 0 ? [232, 131, 58] : [75, 147, 240]).map((c) => c * strength);
  };
}

function clearResults() {
  for (const id of ["measurements", "original", "probabilities", ...METHODS]) {
    const { canvas } = $(`#${id}`).getContext("2d");
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  }
  document.querySelectorAll("output").forEach((output) => output.replaceChildren());
}

function recover() {
  const choice = $("input[name=noise]:checked").value;
  const y = addNoise(measure(model, digit), choice ? Number(choice) : null);
  const start = performance.now();
  const results = recoverAll(model, y);
  const elapsed = performance.now() - start;

  paint("measurements", y, signed(Math.max(...y.map(Math.abs))));
  paint("original", digit, grey);
  paint("probabilities", results.probabilities, grey);
  for (const name of METHODS) {
    paint(name, results[name].x, grey);
    const { mse, f1 } = score(digit, results[name]);
    const error = document.createElement("b");
    error.textContent = mse.toFixed(4);
    $(`output[data-for=${name}]`).replaceChildren("Error ", error, document.createElement("br"), `Pixel match ${Math.round(100 * f1)}%`);
  }
  status.textContent = `Recovered three ways in ${Math.round(elapsed)} ms.`;
}

function update() {
  clearTimeout(pending);
  if (!model) return;
  if (!digit) {
    clearResults();
    status.textContent = PROMPT;
    return;
  }
  status.textContent = "Recovering…";
  pending = setTimeout(recover, 30); // lets the status text appear first
}

function clearPad() {
  ink.fillStyle = "#000";
  ink.fillRect(0, 0, pad.width, pad.height);
}

function readPad() {
  const { data } = ink.getImageData(0, 0, pad.width, pad.height);
  return toMnist(Float64Array.from({ length: pad.width * pad.height }, (_, i) => data[4 * i] / 255), pad.width);
}

let last = null;
function drawTo(event) {
  const box = pad.getBoundingClientRect();
  const point = [((event.clientX - box.left) * pad.width) / box.width, ((event.clientY - box.top) * pad.height) / box.height];
  ink.strokeStyle = "#fff";
  ink.lineWidth = 22;
  ink.lineCap = "round";
  ink.beginPath();
  ink.moveTo(...(last ?? point));
  ink.lineTo(...point);
  ink.stroke();
  last = point;
}

let showingExample = false;
pad.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary) return;
  if (showingExample) clearPad();
  showingExample = false;
  clearTimeout(pending);
  pad.setPointerCapture(event.pointerId);
  drawTo(event);
});
pad.addEventListener("pointermove", (event) => {
  if (last && event.isPrimary) drawTo(event);
});
for (const type of ["pointerup", "pointercancel"]) {
  pad.addEventListener(type, () => {
    if (!last) return;
    last = null;
    digit = readPad();
    update();
  });
}

function showExample(pixels) {
  digit = Float64Array.from(pixels, (v) => v / 255);
  const cell = pad.width / 28;
  clearPad();
  pixels.forEach((v, i) => {
    ink.fillStyle = `rgb(${v} ${v} ${v})`;
    ink.fillRect((i % 28) * cell, Math.floor(i / 28) * cell, cell, cell);
  });
  showingExample = true;
  update();
}

$("#clear").addEventListener("click", () => {
  clearPad();
  digit = null;
  update();
});
$("#noise").addEventListener("change", update);

clearPad();
try {
  const load = async (path) => {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    return response;
  };
  const [manifest, weights] = await Promise.all([
    load("model/model.json").then((r) => r.json()),
    load("model/model.bin").then((r) => r.arrayBuffer()),
  ]);
  model = parseModel(manifest, weights);
  model.examples.forEach((pixels, value) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = value;
    button.setAttribute("aria-label", `Example ${value}`);
    button.addEventListener("click", () => showExample(pixels));
    $("#examples .row").append(button);
  });
  if (digit) update(); // something was drawn while the model loaded
  else showExample(model.examples[5]); // recovers about as well as the average digit
} catch (error) {
  console.error(error);
  status.textContent = "The model could not be loaded. Check your connection and reload the page.";
}
