import assert from "node:assert/strict";
import { DEFAULT_INPUTS, DEFAULT_TOLERANCES, MODEL, evaluate, logistic, summarizeTerms } from "./model.js";

let assertions = 0;
function near(actual, expected, tolerance = 1e-12) {
  assert.ok(Math.abs(actual - expected) <= tolerance, String(actual) + " differs from " + String(expected));
  assertions += 1;
}

const measured = evaluate(DEFAULT_INPUTS);
near(measured.score, -0.075);
near(measured.terms[0].value, 0.95);
near(measured.terms[1].value, 0.35);
near(measured.terms[2].value, -0.175);
near(measured.certificate.bound, 0.2125);
near(measured.probability, 1 / (1 + Math.exp(0.075)));
near(summarizeTerms(measured, 2).remainder, -0.175);
near(summarizeTerms(measured, 1).remainder, 0.175);
for (const count of [1, 2, 4]) near(summarizeTerms(measured, count).reconstructedScore, measured.score);

const missing = evaluate({ ...DEFAULT_INPUTS, vibrationMissing: true, vibration: null });
near(missing.score, 0.025);
near(missing.certificate.bound, 0.0875);
near(missing.terms[1].value, 0);
near(missing.terms[3].value, 0.45);
near(evaluate({ ...DEFAULT_INPUTS, vibrationMissing: true, vibration: 900 }).score, missing.score);
near(missing.score - measured.score, 0.45 - 0.35);
const zeroTolerance = { temperature: 0, vibration: 0, load: 0 };
const exact = evaluate(DEFAULT_INPUTS, zeroTolerance);
near(exact.certificate.lowerProbability, exact.probability);
near(exact.certificate.upperProbability, exact.probability);

near(logistic(0), 0.5);
near(logistic(1000), 1);
near(logistic(-1000), 0);
assert.throws(() => evaluate({ ...DEFAULT_INPUTS, temperature: 91 }), RangeError);
assert.throws(() => evaluate({ ...DEFAULT_INPUTS, vibration: NaN }), TypeError);
assert.throws(() => evaluate({ ...DEFAULT_INPUTS, load: 19 }), RangeError);
assert.throws(() => evaluate(DEFAULT_INPUTS, { ...DEFAULT_TOLERANCES, temperature: -1 }), RangeError);
assertions += 4;

let seed = 20261220;
function random() {
  seed = (1664525 * seed + 1013904223) >>> 0;
  return seed / 4294967296;
}
const clamp = (value, specification) => Math.max(specification.min, Math.min(specification.max, value));
for (let trial = 0; trial < 40; trial += 1) {
  const x = {
    temperature: 30 + random() * 60,
    vibration: random() * 8,
    load: 20 + random() * 80,
    vibrationMissing: trial % 2 === 0
  };
  const tolerances = { temperature: random() * 3, vibration: random() * 0.5, load: random() * 5 };
  const center = evaluate(x, tolerances);
  for (const count of [1, 2, 4]) near(summarizeTerms(center, count).reconstructedScore, center.score);
  for (let corner = 0; corner < 8; corner += 1) {
    const perturbed = { ...x };
    ["temperature", "vibration", "load"].forEach((name, axis) => {
      const direction = corner & (1 << axis) ? 1 : -1;
      perturbed[name] = clamp(x[name] + direction * tolerances[name], MODEL.features[name]);
    });
    const result = evaluate(perturbed, zeroTolerance);
    assert.ok(Math.abs(result.score - center.score) <= center.certificate.bound + 1e-12);
    assert.ok(result.probability >= center.certificate.lowerProbability - 1e-12);
    assert.ok(result.probability <= center.certificate.upperProbability + 1e-12);
    assertions += 3;
  }
}
console.log("Passed " + assertions + " numerical assertions, including 320 measurement-box corners.");
