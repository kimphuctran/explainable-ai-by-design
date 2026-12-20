export const MODEL = Object.freeze({
  intercept: -1.2,
  missingVibrationTerm: 0.45,
  vibrationReference: 2,
  features: Object.freeze({
    temperature: Object.freeze({ label: "Temperature", unit: "°C", min: 30, max: 90, reference: 50, scale: 20, slopeBound: 0.07 }),
    vibration: Object.freeze({ label: "Vibration", unit: "mm/s RMS", min: 0, max: 8, reference: 2, scale: 2, slopeBound: 0.625 }),
    load: Object.freeze({ label: "Load", unit: "%", min: 20, max: 100, reference: 60, scale: 40, slopeBound: 0.00875 })
  })
});

export const DEFAULT_INPUTS = Object.freeze({
  temperature: 70,
  vibration: 3,
  load: 40,
  vibrationMissing: false
});

export const DEFAULT_TOLERANCES = Object.freeze({
  temperature: 1,
  vibration: 0.2,
  load: 2
});

export const PRESETS = Object.freeze({
  reference: Object.freeze({ temperature: 50, vibration: 2, load: 60, vibrationMissing: false }),
  measured: DEFAULT_INPUTS,
  missing: Object.freeze({ temperature: 70, vibration: 3, load: 40, vibrationMissing: true })
});

function measuredNumber(value, specification) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(specification.label + " must be a finite number.");
  }
  if (value < specification.min || value > specification.max) {
    throw new RangeError(specification.label + " is outside the stated domain.");
  }
  return value;
}

function toleranceNumber(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(name + " tolerance must be finite and nonnegative.");
  }
  return value;
}

export function logistic(score) {
  if (typeof score !== "number" || !Number.isFinite(score)) {
    throw new TypeError("The score must be finite.");
  }
  if (score >= 0) return 1 / (1 + Math.exp(-score));
  const exponential = Math.exp(score);
  return exponential / (1 + exponential);
}

export function evaluate(inputs, tolerances = DEFAULT_TOLERANCES) {
  if (!inputs || typeof inputs.vibrationMissing !== "boolean") {
    throw new TypeError("The vibration missingness flag must be explicit.");
  }
  const temperature = measuredNumber(inputs.temperature, MODEL.features.temperature);
  const load = measuredNumber(inputs.load, MODEL.features.load);
  const missing = inputs.vibrationMissing;
  const vibration = missing
    ? MODEL.vibrationReference
    : measuredNumber(inputs.vibration, MODEL.features.vibration);

  const t = (temperature - 50) / 20;
  const v = (vibration - 2) / 2;
  const l = (load - 60) / 40;
  const terms = [
    { id: "temperature", label: "Temperature", value: 0.8 * t + 0.15 * t * t, detail: "0.8t + 0.15t²" },
    { id: "vibration", label: "Vibration", value: 0.65 * v + 0.1 * v * v, detail: missing ? "Reference input: 2 mm/s RMS" : "0.65v + 0.10v²" },
    { id: "load", label: "Load", value: 0.35 * l, detail: "0.35l" },
    { id: "missingness", label: "Vibration missingness", value: missing ? MODEL.missingVibrationTerm : 0, detail: "0.45m" }
  ];
  const score = MODEL.intercept + terms.reduce((sum, term) => sum + term.value, 0);

  const deltaTemperature = toleranceNumber(tolerances.temperature, "Temperature");
  const deltaVibration = toleranceNumber(tolerances.vibration, "Vibration");
  const deltaLoad = toleranceNumber(tolerances.load, "Load");
  const boundTerms = [
    { id: "temperature", label: "Temperature", value: MODEL.features.temperature.slopeBound * deltaTemperature },
    { id: "vibration", label: "Vibration", value: missing ? 0 : MODEL.features.vibration.slopeBound * deltaVibration },
    { id: "load", label: "Load", value: MODEL.features.load.slopeBound * deltaLoad }
  ];
  const bound = boundTerms.reduce((sum, term) => sum + term.value, 0);
  return {
    intercept: MODEL.intercept,
    inputs: { temperature, vibration: missing ? null : vibration, load, vibrationMissing: missing },
    effectiveVibration: vibration,
    coordinates: { t, v, l, m: Number(missing) },
    terms,
    score,
    probability: logistic(score),
    certificate: {
      bound,
      terms: boundTerms,
      lowerScore: score - bound,
      upperScore: score + bound,
      lowerProbability: logistic(score - bound),
      upperProbability: logistic(score + bound)
    }
  };
}

export function summarizeTerms(evaluation, visibleCount = 2) {
  if (!Number.isInteger(visibleCount) || visibleCount < 1 || visibleCount > evaluation.terms.length) {
    throw new RangeError("Choose between one and four displayed terms.");
  }
  const ranked = evaluation.terms.map((term, order) => ({ ...term, order }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value) || a.order - b.order);
  const visible = ranked.slice(0, visibleCount);
  const omitted = ranked.slice(visibleCount);
  const remainder = omitted.reduce((sum, term) => sum + term.value, 0);
  const reconstructedScore = evaluation.intercept
    + visible.reduce((sum, term) => sum + term.value, 0)
    + remainder;
  return {
    visible,
    omitted,
    remainder,
    reconstructedScore,
    residual: evaluation.score - reconstructedScore
  };
}
