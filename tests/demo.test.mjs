// Checks the browser demo's maths against Python's answers. Run: node --test tests/
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { addNoise, measure, parseModel, recoverAll, score, toMnist } from "../docs/recovery.js";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const bytes = read("../docs/model/model.bin");
const model = parseModel(
  JSON.parse(read("../docs/model/model.json")),
  bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length),
);
const cases = JSON.parse(read("demo_fixture.json"));

const largestGap = (a, b) => a.reduce((gap, v, i) => Math.max(gap, Math.abs(v - b[i])), 0);

cases.forEach((expected, i) => {
  test(`recovery matches Python, case ${i}`, () => {
    const actual = recoverAll(model, Float64Array.from(expected.y));
    assert.ok(largestGap(actual.probabilities, expected.probabilities) < 1e-4);
    assert.ok(largestGap(actual.ridge.x, expected.ridge) < 1e-4);
    assert.ok(largestGap(actual.weightedIsta.x, expected.weightedIsta) < 1e-3);
    assert.ok(largestGap(actual.ista.x, expected.ista) < 1e-3);
  });
});

test("measuring an example digit matches Python", () => {
  const x = model.examples[2].map((v) => v / 255);
  assert.ok(largestGap(measure(model, x), cases[0].y) < 1e-5);
});

test("noise has the requested strength", () => {
  const y = new Float64Array(200_000).fill(2);
  const noise = addNoise(y, 10).map((v) => v - 2);
  const power = noise.reduce((sum, v) => sum + v * v, 0) / noise.length;
  assert.ok(Math.abs(power - 0.4) < 0.01);
  assert.equal(addNoise(y, null), y);
});

test("score", () => {
  const perfect = score([0, 1], { x: [0, 1], support: [0, 1] });
  assert.deepEqual(perfect, { mse: 0, f1: 1 });
});

test("drawings are centred and scaled like MNIST", () => {
  assert.equal(toMnist(new Float64Array(100), 10), null);
  const size = 280;
  const drawing = new Float64Array(size * size);
  for (let r = 10; r < 110; r++) for (let q = 200; q < 240; q++) drawing[r * size + q] = 1;
  const image = toMnist(drawing, size);
  const used = [...image.keys()].filter((i) => image[i] > 0);
  const rows = used.map((i) => Math.floor(i / 28));
  const cols = used.map((i) => i % 28);
  assert.deepEqual([Math.min(...rows), Math.max(...rows)], [4, 23]);
  assert.deepEqual([Math.min(...cols), Math.max(...cols)], [10, 17]);
});
